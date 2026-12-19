"""GMCR 同轴、匀速前进。默认自动读取同目录 calibration.json。
python gmcr_run.py scan.mp4 --speed 60 --diameter 17.73 --out out60
--start / --end 单位秒，建议限定已进入管内的匀速段。--center 只接收管内序列共享中心。
"""
import argparse, json, csv
from pathlib import Path
import cv2
import numpy as np
def circle_from_3pts(p1, p2, p3):
    """从三点计算圆心和半径（如果共线返回 (None, None)）"""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    a = x1 - x2; b = y1 - y2
    c = x1 - x3; d = y1 - y3
    e = ((x1**2 - x2**2) + (y1**2 - y2**2)) / 2.0
    f = ((x1**2 - x3**2) + (y1**2 - y3**2)) / 2.0
    denom = a * d - b * c
    if abs(denom) < 1e-8:
        return None, None
    cx = (d*e - b*f) / denom
    cy = (-c*e + a*f) / denom
    r = np.hypot(cx - x1, cy - y1)
    return (cx, cy), r

def gauss_newton_circle_fit(xs, ys, cx0, cy0, r0, max_iters=100, tol=1e-6, huber_delta=3.0):
    """Gauss-Newton 最小化几何误差进行精修"""
    cx, cy, r = float(cx0), float(cy0), float(r0)
    ptsN = xs.shape[0]
    
    # 存储每次迭代的结果用于可视化
    history = [(cx, cy, r)]
    
    for it in range(max_iters):
        dx = xs - cx
        dy = ys - cy
        dist = np.hypot(dx, dy)
        dist = np.where(dist == 0.0, 1e-8, dist)
        residuals = dist - r

        abs_res = np.abs(residuals)
        w = np.ones_like(residuals)
        mask = abs_res > huber_delta
        w[mask] = huber_delta / abs_res[mask]

        J = np.empty((ptsN, 3), dtype=np.float64)
        J[:, 0] = -(dx / dist)
        J[:, 1] = -(dy / dist)
        J[:, 2] = -1.0

        W = w
        JW = J * W[:, None]
        H = JW.T @ J
        g = JW.T @ residuals
        
        try:
            delta = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            delta, *_ = np.linalg.lstsq(H, -g, rcond=None)

        cx_new = cx + delta[0]
        cy_new = cy + delta[1]
        r_new = r + delta[2]
        
        history.append((cx_new, cy_new, r_new))

        if np.hypot(delta[0], delta[1]) < tol and abs(delta[2]) < tol:
            cx, cy, r = cx_new, cy_new, r_new
            break
        cx, cy, r = cx_new, cy_new, r_new

    return cx, cy, r, history


def detect(frame):
    """沿用原稿的暗区阈值、最大连通域、RANSAC 和 Huber 精修，去掉真值依赖。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (35,35), 0)
    mask = (gray <= gray.min()+0.6*(gray.mean()-gray.min())).astype('uint8')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None
    label = 1 + np.argmax(stats[1:,cv2.CC_STAT_AREA])
    y,x = np.where(cv2.Canny((labels==label).astype('uint8')*255,50,150))
    pts = np.column_stack((x,y)).astype(float)
    if len(pts)<10:
        return None
    rng = np.random.default_rng(23)
    best = None
    nbest = 0
    for _ in range(1200):
        c,r = circle_from_3pts(*pts[rng.choice(len(pts),3,replace=False)])
        if c is None:
            continue
        valid = np.abs(np.hypot(x-c[0], y-c[1])-r) <= 3.5
        n = valid.sum()
        if n > nbest:
            best,nbest = (valid,c,r),n
        if n > .95*len(pts):
            break
    if nbest < max(3,.1*len(pts)):
        return None
    valid,c,r = best
    cx,cy,r,_ = gauss_newton_circle_fit(*pts[valid].T,*c,r,200,1e-7,2.5)
    if 0<cx<gray.shape[1]-1 and 0<cy<gray.shape[0]-1 and r>0:
        return cx,cy
    return None

def center_estimate(cap, first, stop):
    centers=[]
    for i in np.unique(np.linspace(first,stop-1,6).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
        ok, frame=cap.read()
        if ok:
            c=detect(frame)
            if c is not None:
                centers.append(c)
    if len(centers)>=2:
        p=np.asarray(centers)
        d=np.linalg.norm(p[:,None]-p[None,:],axis=-1)
        np.fill_diagonal(d,np.inf)
        p=p[d.min(1)<=8]
        if len(p)>=2:
            return np.median(p,axis=0)
    raise ValueError("有效圆心不足，请检查源帧后用 --center cx cy 固定原图圆心")

def geometry(a,lo,hi):
    if a.lut:
        # 允许相对距离，取值随离相机距离增大而增大，像素半径应递减
        table=np.loadtxt(a.lut,delimiter=',',ndmin=2)
        if table.shape[1]!=2 or len(table)<2 or not np.isfinite(table).all():
            raise ValueError('LUT 应为至少两行有穷数值 s_mm,r_px，无表头')
        s,r=table[table[:,0].argsort()].T
        if not (np.all(np.diff(s)>0) and np.all(np.diff(r)<0) and min(r)>0):
            raise ValueError('标定表应满足 s 递增、r 严格递减')
        def project(z): return np.interp(z,s,r,left=np.nan,right=np.nan)
        def inverse(y): return np.interp(y,r[::-1],s[::-1],left=np.nan,right=np.nan)
        hi,lo=min(hi,r[0]),max(lo,r[-1])
    else:
        f,k1,k2,k3,k4=a.kb
        if not (a.valid_radius and a.valid_radius>0 and f>0):
            raise ValueError('KB 需指定正的 --valid-radius 和焦距')
        def h(t):
            u=t*t
            return f*t*(1+u*(k1+u*(k2+u*(k3+u*k4))))
        hi=min(hi,a.valid_radius)
        t=np.linspace(0,np.pi/2,65537)
        y=h(t)
        end=np.flatnonzero(y>=hi)
        if not len(end) or not np.all(np.diff(y[:end[0]+1])>0):
            raise ValueError('所用半径超出 KB 前视单调区间，请检查相机模型和分辨率')
        t,y=t[:end[0]+1],y[:end[0]+1]
        def project(z): return h(np.arctan2(a.diameter/2,z))
        def inverse(r): return a.diameter/2/np.tan(np.interp(r,y,t,left=np.nan,right=np.nan))
    if hi<=lo: raise ValueError('标定范围与有效环带无交集')
    return project,inverse,float(inverse(hi)),float(inverse(lo))

def configure(a):
    a.principal=None
    if a.kb or a.lut:return a
    a.calib=a.calib or str(Path(__file__).with_name('calibration.json'))
    cal=json.loads(Path(a.calib).read_text(encoding='utf8'))
    if cal['model']!='KB4_equal_f_zero_skew' or cal['min_h_prime_px_per_rad']<=0:
        raise ValueError('需要经过单调性检查的 KB4 等焦距参数')
    a.kb=cal['kb_args']; a.principal=cal['principal_point_px']; a.image_size=cal['image_size']
    a.valid_radius=min(cal['valid_radius_px'],a.valid_radius if a.valid_radius is not None else np.inf)
    return a

def make_maps(a, shape, center, fps):
    cx, cy = center
    h, w = shape[:2]

    # ---------- 分辨率一致性检查（允许 1% 以内偏差） ----------
    if a.principal is not None and getattr(a, 'image_size', None) is not None:
        cal_w, cal_h = a.image_size
        tol = 0.01  # 相对误差阈值，1%
        if (abs(w - cal_w) / max(cal_w, 1) > tol) or (abs(h - cal_h) / max(cal_h, 1) > tol):
            raise ValueError(
                f'分辨率与标定不一致: 当前 {w}x{h}, 标定 {cal_w}x{cal_h}, '
                f'相对差 ({abs(w-cal_w)/max(cal_w,1)*100:.2f}%, '
                f'{abs(h-cal_h)/max(cal_h,1)*100:.2f}%) 超过 {tol*100:.0f}% 阈值'
            )
        else:
            # 在容差内：若尺寸不完全相等，按比例缩放主点与有效半径
            if (w, h) != (cal_w, cal_h):
                sx = w / cal_w
                sy = h / cal_h
                a.principal = (a.principal[0] * sx, a.principal[1] * sy)
                if getattr(a, 'valid_radius', None) is not None:
                    a.valid_radius = a.valid_radius * min(sx, sy)
                print(f'提示: 分辨率与标定有 ≤{tol*100:.0f}% 偏差，已按比例缩放主点与有效半径 '
                      f'({cal_w}x{cal_h} -> {w}x{h})')

    hi = int(min(cx, cy, w - 1 - cx, h - 1 - cy))
    lo = int(.45 * hi)
    if lo < 1 or hi <= lo:
        raise ValueError('圆心或半径无效')
    dz=a.speed/fps
    pitch=np.pi*a.diameter/a.width
    n=round(dz/pitch)
    if not (1<=n<=a.height): raise ValueError('请检查速度、帧率和展开尺寸')
    delta=dz/n
    i=int(a.height*a.ratio)
    i=min(i,a.height-n)
    # 原函数先展开再 flip_vertical=True 和转置，下式等价地直接取原图坐标
    dr=(hi-lo)/(a.height-1)
    old=hi-(i+np.arange(n))*dr
    mid=hi-a.ratio*(hi-lo)
    centered=mid-((np.arange(n)+.5)-n/2)*dr
    if centered.min()<lo or centered.max()>hi: raise ValueError('中心对称对照超出环带，请调整 --ratio')
    radii={'legacy':old,'centered':centered}
    info=dict(center_xy=list(map(float,center)),r_min=lo,r_max=hi,step_mm=dz,columns=n,
              delta_mm=delta,legacy_display_mm_per_px=pitch,legacy_scale_ratio=pitch/delta,
              legacy_radius_first_last_px=[float(old[0]),float(old[-1])])
    if a.kb or a.lut:
        # 原始对照保持自己的径向范围。只对标定版施加支持域限制。
        hi_kb=hi
        if a.principal is not None:
            shift=float(np.linalg.norm(np.subtract(center,a.principal)))
            hi_kb=min(hi,a.valid_radius-shift)
            info.update(principal_to_center_px=shift,calibrated_max_radius_from_center_px=hi_kb)
            if shift>8:
                print('提示：管内中心与主点偏移超过 8 px（诊断提示），请检查对中与坐标系。直接平移中心仅为同轴近似。')
        project,inverse,smin,smax=geometry(a,lo,hi_kb)
        s0=(smin+smax)/2 if a.s0 is None else a.s0
        if s0-dz/2<smin+a.margin-1e-9 or s0+dz/2>smax-a.margin+1e-9:
            raise ValueError(f'区间超出有效范围 [{smin:.4f},{smax:.4f}] mm，检查余量、速度或标定')
        offsets=(np.arange(n)+.5)*delta-dz/2
        radii['gmcr_kb' if a.kb else 'empirical']=project(s0+offsets)
        info.update(s0_mm=s0,s_visible_mm=[smin,smax])
        if a.kb:
            rr=radii['gmcr_kb']
            info.update(kb_radius_first_last_px=[float(rr[0]),float(rr[-1])],
                        kb_edge_radii_px=project(s0+np.array([-dz/2,dz/2])).tolist())
        # 同参考半径的附加标定对照，区分采样带位置与非线性校正
        same=float(inverse(mid)) if mid<=hi_kb else np.nan
        if smin+a.margin+dz/2<=same<=smax-a.margin-dz/2:
            radii['same_radius_cal']=project(same+offsets)
            info['same_radius_s0_mm']=same
        for key in ['legacy','centered']:
            r=radii[key]
            if r[0]+dr/2>hi_kb:continue
            bounds=inverse(np.array([r[0]+dr/2,r[-1]-dr/2]))
            if np.isfinite(bounds).all():
                span=float(bounds[1]-bounds[0])
                info[key+'_sample_span_mm']=span
                info[key+'_gap_mm_positive_is_missing']=dz-span
    maps={}
    for key,r in radii.items():
        theta=np.arange(a.width)*2*np.pi/(a.width-1 if key=='legacy' else a.width)
        x=cx+np.cos(theta[:,None])*r
        y=cy+np.sin(theta[:,None])*r
        if key in ('gmcr_kb','same_radius_cal') and a.principal is not None:
            if np.hypot(x-a.principal[0],y-a.principal[1]).max()>a.valid_radius+1e-6:
                raise ValueError('KB 采样超出了标定覆盖范围')
        if not (np.isfinite(x+y).all() and x.min()>=0 and y.min()>=0 and x.max()<=w-1 and y.max()<=h-1):
            raise ValueError('采样点超出原图范围')
        maps[key]=(x.astype('float32'),y.astype('float32'))
    return maps,info

def save(p,img):
    if not cv2.imwrite(str(p),img): raise IOError(str(p))

def run(a):
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise OSError('视频打不开')
    fps=a.fps or cap.get(cv2.CAP_PROP_FPS)
    print('采用扫描帧率',fps,'fps。需与管内运动速度和原视频时间戳匹配。')
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not (fps>0 and total>0 and a.speed>0 and a.diameter>0 and a.width>1 and a.height>1
            and a.margin>=0 and 0<a.ratio<1): raise ValueError('请检查帧率、视频长度与参数')
    first=round(a.start*fps)
    stop=total if a.end is None else min(total,round(a.end*fps))
    if not 0<=first<stop: raise ValueError('时间区间无效，使用 [start,end)')
    c=a.center if a.center is not None else center_estimate(cap,first,stop)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    stamps=None
    if a.timestamps:
        stamps=np.loadtxt(a.timestamps,ndmin=1)
        if stamps.ndim!=1 or len(stamps)<stop or not np.isfinite(stamps[first:stop]).all():
            raise ValueError('时间戳需与整段解码帧逐行对应，单位秒')
    ids=np.arange(stop-first)
    if stamps is not None:
        phase=(stamps[first:stop]-stamps[first])*fps
        ids=np.rint(phase).astype(int)
        if (np.diff(ids)<1).any() or np.max(abs(phase-ids))>.25 or ids[-1]>10*len(ids):
            raise ValueError('时间戳不符合均匀采样伴少量丢帧的假设，请核实采集时钟')
    log=[]
    for j,slot in enumerate(ids):
        ok,frame=cap.read()
        if not ok: raise IOError(f'第 {first+j} 帧解码失败，已停止，未压缩缺口')
        if j==0:
            shape=frame.shape
            maps,info=make_maps(a,shape,c,fps)
            n=info['columns']
            size=(int(ids[-1])+1)*n
            canvases={k:np.zeros((a.width,size,3),np.uint8) for k in maps}
            valid=np.zeros(size,np.uint8)
            print(json.dumps(info,ensure_ascii=False,indent=2))
        if frame.shape!=shape: raise ValueError('帧分辨率发生改变')
        idx=slice(slot*n,(slot+1)*n)
        valid[idx]=255
        for key,(x,y) in maps.items():
            canvases[key][:,idx]=cv2.remap(frame,x,y,cv2.INTER_LINEAR)
        log.append((first+j,cap.get(cv2.CAP_PROP_POS_MSEC),int(slot),int(slot*n),int((slot+1)*n)))
        if j in (0,len(ids)//4,len(ids)//2,3*len(ids)//4,len(ids)-1):
            save(out/f'raw_{first+j}.png',frame)
            overlay=frame.copy()
            for key,color in [('legacy',(0,0,255)),('gmcr_kb',(0,255,0)),('empirical',(0,255,0))]:
                if key in maps:
                    for col in [0,-1]:
                        pts=np.column_stack([m[:,col] for m in maps[key]])
                        cv2.polylines(overlay,[np.rint(pts).astype('int32')],True,color,1)
            save(out/f'rings_{first+j}.png',overlay)
    cap.release()
    for key,data in canvases.items(): save(out/(key+'.png'),data)
    save(out/'valid_columns.png',valid[None,:])
    with (out/'frames.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame_index','decoder_ms_unverified','slot','col_begin','col_end_exclusive'])
        writer.writerows(log)
    info.update(fps=fps,shape=shape,frames=len(ids),missing_slots=int(ids[-1]+1-len(ids)),
                nominal_grid_extent_mm=size*info['delta_mm'],
                first_last_camera_travel_mm=float(ids[-1])*info['step_mm'],
                parameters=vars(a))
    (out/'metrics.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    if stamps is None: print('未提供硬件时间戳，按连续帧处理，无法判定隐性掉帧。')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video')
    p.add_argument('--out',required=True)
    p.add_argument('--speed',type=float,required=True,help='mm/s')
    p.add_argument('--diameter',type=float,default=17.73)
    p.add_argument('--center',type=float,nargs=2,metavar=('CX','CY'))
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--end',type=float)
    p.add_argument('--fps',type=float,help='真实采集频率，默认从文件读取')
    p.add_argument('--timestamps',help='硬件时间戳，一行一个秒数，对应整段解码帧')
    p.add_argument('--ratio',type=float,default=.5)
    p.add_argument('--width',type=int,default=1000)
    p.add_argument('--height',type=int,default=500)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--calib',help='默认读取脚本旁的 calibration.json')
    g.add_argument('--kb',type=float,nargs=5,metavar=('F','K1','K2','K3','K4'))
    g.add_argument('--lut',help='独立实测的 s_mm,r_px CSV，无表头')
    p.add_argument('--valid-radius',type=float,help='KB 标定可信最大半径，px')
    p.add_argument('--s0',type=float,help='指定相对轴向采样中心，mm')
    p.add_argument('--margin',type=float,default=.5)
    run(configure(p.parse_args()))
