import cv2
import numpy as np
import sys
import os
from pathlib import Path
import matplotlib.pyplot as plt

# ==========================================
# Part 1: 数学与拟合辅助函数 (保持不变)
# ==========================================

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

def ransac_circle_with_visualization(xs, ys, timestamp_str, debug_dir, original_frame=None, n_iters=1000, inlier_thresh=3.0, min_inliers_ratio=0.3):
    """RANSAC 找到最稳定的圆（直接在原图上可视化）"""
    N = xs.shape[0]
    pts = np.column_stack([xs, ys])
    best_cnt = 0
    best_model = None
    best_inlier_mask = None
    best_iter_info = None

    if N < 3:
        return None, None, None

    rng = np.random.default_rng()

    for i in range(n_iters):
        idx = rng.choice(N, 3, replace=False)
        p1, p2, p3 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        model_center, model_r = circle_from_3pts(p1, p2, p3)
        if model_center is None:
            continue
        cx, cy = model_center
        
        dists = np.hypot(xs - cx, ys - cy)
        residuals = np.abs(dists - model_r)
        inlier_mask = residuals <= inlier_thresh
        cnt = inlier_mask.sum()
        
        # 每50次迭代或找到更好的模型时保存可视化
        if (cnt > best_cnt or i % 50 == 0) and original_frame is not None:
            # 在原图上绘制当前迭代的结果
            temp_viz = original_frame.copy()
            
            # 绘制所有点（绿色内点，红色外点，灰色未分类）
            for j, (x, y) in enumerate(pts):
                if j in idx:  # 当前选中的三个点用特殊颜色
                    continue
                color = (0, 255, 0) if inlier_mask[j] else (0, 0, 255)
                cv2.circle(temp_viz, (int(x), int(y)), 1, color, -1)
            
            # 绘制选择的三个点（用大圆点突出显示）
            colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # 红、绿、蓝
            for j, (p, color) in enumerate(zip([p1, p2, p3], colors)):
                cv2.circle(temp_viz, (int(p[0]), int(p[1])), 5, color, -1)
                cv2.circle(temp_viz, (int(p[0]), int(p[1])), 7, (255, 255, 255), 2)
            
            # 绘制当前圆
            if model_center is not None:
                cv2.circle(temp_viz, (int(cx), int(cy)), int(model_r), (0, 255, 255), 2)
                cv2.circle(temp_viz, (int(cx), int(cy)), 4, (0, 0, 255), -1)
                
                # 添加文本信息
                cv2.putText(temp_viz, f"RANSAC Iter: {i}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(temp_viz, f"Inliers: {cnt}/{N} ({cnt/N*100:.1f}%)", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText((GT_CX, GT_CY), f"Ground Truth", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(temp_viz, f"Center: ({cx:.1f}, {cy:.1f})", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(temp_viz, f"Radius: {model_r:.1f}", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # 计算与真值的误差
                error = np.hypot(cx - GT_CX, cy - GT_CY)
                cv2.putText(temp_viz, f"Error to GT: {error:.2f} px", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # 保存当前迭代的可视化
            cv2.imwrite(str(debug_dir / f"{timestamp_str}_ransac_iter_{i:04d}.jpg"), temp_viz)
        
        if cnt > best_cnt:
            best_cnt = cnt
            best_model = (cx, cy, model_r)
            best_inlier_mask = inlier_mask
            best_iter_info = (i, p1, p2, p3, cx, cy, model_r)
            if best_cnt > 0.95 * N:
                break

    if best_model is None:
        return None, None, None

    if best_cnt < max(3, int(min_inliers_ratio * N)):
        return None, None, None

    # 保存最佳结果的可视化
    if best_iter_info and original_frame is not None:
        best_viz = original_frame.copy()
        i, p1, p2, p3, cx, cy, r = best_iter_info
        
        # 绘制所有内点（绿色）和外点（红色）
        for j, (x, y) in enumerate(pts):
            color = (0, 255, 0) if best_inlier_mask[j] else (0, 0, 255)
            cv2.circle(best_viz, (int(x), int(y)), 1, color, -1)
        
        # 绘制最佳圆的三个点
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
        for j, (p, color) in enumerate(zip([p1, p2, p3], colors)):
            cv2.circle(best_viz, (int(p[0]), int(p[1])), 6, color, -1)
            cv2.circle(best_viz, (int(p[0]), int(p[1])), 8, (255, 255, 255), 2)
        
        # 绘制最佳圆
        cv2.circle(best_viz, (int(cx), int(cy)), int(r), (0, 255, 255), 3)
        cv2.circle(best_viz, (int(cx), int(cy)), 6, (0, 0, 255), -1)
        
        # 添加详细的统计信息
        cv2.putText(best_viz, f"RANSAC BEST RESULT - Iter: {i}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(best_viz, f"Inliers: {best_cnt}/{N} ({best_cnt/N*100:.1f}%)", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText((GT_CX, GT_CY), f"Ground Truth", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(best_viz, f"Center: ({cx:.2f}, {cy:.2f})", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(best_viz, f"Radius: {r:.2f}", (10, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        error = np.hypot(cx - GT_CX, cy - GT_CY)
        cv2.putText(best_viz, f"Error to GT: {error:.2f} px", (10, 190), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imwrite(str(debug_dir / f"{timestamp_str}_ransac_best.jpg"), best_viz)

    return (best_model[0], best_model[1]), best_model[2], best_inlier_mask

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

def fit_circle_ransac_refine_with_visualization(edges, debug_vis_img=None, timestamp_str="", debug_dir=None, original_frame=None):
    """输入边缘二值图，返回 (cx, cy, r) 并直接在原图上可视化中间过程"""
    ys, xs = np.where(edges > 0)
    if xs.size < 10:
        return None

    # 设置真值圆心

    # 保存边缘点分布图（在原图上）
    if debug_dir is not None and original_frame is not None:
        edge_viz = original_frame.copy()
        for x, y in zip(xs, ys):
            cv2.circle(edge_viz, (int(x), int(y)), 1, (0, 255, 0), -1)
        
        # 添加边缘点统计信息
        cv2.putText(edge_viz, f"Edge Points: {len(xs)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(edge_viz, f"X range: [{np.min(xs)}, {np.max(xs)}]", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(edge_viz, f"Y range: [{np.min(ys)}, {np.max(ys)}]", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imwrite(str(debug_dir / f"{timestamp_str}_edge_points.jpg"), edge_viz)

    n_iters = 1200
    inlier_thresh = 3.5
    min_inliers_ratio = 0.1
    
    # 使用带可视化的RANSAC（传入原图）
    model_center, model_r, inlier_mask = ransac_circle_with_visualization(
        xs, ys, timestamp_str, debug_dir, 
        original_frame=original_frame,
        n_iters=n_iters,
        inlier_thresh=inlier_thresh,
        min_inliers_ratio=min_inliers_ratio
    )
    
    if model_center is None:
        try:
            A = np.column_stack([2*xs, 2*ys, np.ones_like(xs)])
            b = xs**2 + ys**2
            cx_l, cy_l, c_l = np.linalg.lstsq(A, b, rcond=None)[0]
            cx0, cy0 = cx_l, cy_l
            r0 = np.sqrt(cx_l*cx_l + cy_l*cy_l + c_l)
            inlier_mask = np.ones_like(xs, dtype=bool)
            
            # 保存最小二乘拟合结果（在原图上）
            if debug_dir is not None and original_frame is not None:
                ls_viz = original_frame.copy()
                for x, y in zip(xs, ys):
                    cv2.circle(ls_viz, (int(x), int(y)), 1, (0, 255, 0), -1)
                cv2.circle(ls_viz, (int(cx0), int(cy0)), int(r0), (255, 0, 0), 2)
                cv2.circle(ls_viz, (int(cx0), int(cy0)), 5, (0, 0, 255), -1)
                
                # 添加最小二乘拟合信息
                cv2.putText(ls_viz, "Least Squares Fit", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                cv2.putText(ls_viz, f"Center: ({cx0:.2f}, {cy0:.2f})", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(ls_viz, f"Radius: {r0:.2f}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                error = np.hypot(cx0 - GT_CX, cy0 - GT_CY)
                cv2.putText(ls_viz, f"Error to GT: {error:.2f} px", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                cv2.imwrite(str(debug_dir / f"{timestamp_str}_least_squares_fit.jpg"), ls_viz)
        except:
            return None
    else:
        cx0, cy0 = model_center
        r0 = model_r

    xs_in = xs[inlier_mask]
    ys_in = ys[inlier_mask]
    
    if len(xs_in) < 3:
        return cx0, cy0, r0
    
    # Gauss-Newton优化过程可视化（在原图上）
    if debug_dir is not None and original_frame is not None:
        gn_before_viz = original_frame.copy()
        # 绘制所有内点
        for x, y in zip(xs_in, ys_in):
            cv2.circle(gn_before_viz, (int(x), int(y)), 1, (0, 255, 0), -1)
        # 绘制初始圆
        cv2.circle(gn_before_viz, (int(cx0), int(cy0)), int(r0), (255, 0, 0), 3)
        cv2.circle(gn_before_viz, (int(cx0), int(cy0)), 5, (0, 0, 255), -1)
        
        # 添加初始参数信息
        cv2.putText(gn_before_viz, "Before Gauss-Newton", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.putText((GT_CX, GT_CY), f"Ground Truth", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(gn_before_viz, f"Initial Center: ({cx0:.2f}, {cy0:.2f})", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(gn_before_viz, f"Initial Radius: {r0:.2f}", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(gn_before_viz, f"Inlier Points: {len(xs_in)}", (10, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        error = np.hypot(cx0 - GT_CX, cy0 - GT_CY)
        cv2.putText(gn_before_viz, f"Error to GT: {error:.2f} px", (10, 190), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imwrite(str(debug_dir / f"{timestamp_str}_gn_before.jpg"), gn_before_viz)
    
    # 使用修改后的Gauss-Newton函数，获取历史记录
    cx_ref, cy_ref, r_ref, history = gauss_newton_circle_fit(
        xs_in.astype(np.float64), ys_in.astype(np.float64),
        cx0, cy0, r0,
        max_iters=200, tol=1e-7, huber_delta=2.5
    )

    # 保存Gauss-Newton迭代过程（在原图上）
    if debug_dir is not None and original_frame is not None and len(history) > 1:
        for idx, (hcx, hcy, hr) in enumerate(history):
            if idx % 10 == 0 or idx == len(history) - 1:  # 每10次迭代保存一次，包括最后一次
                gn_iter_viz = original_frame.copy()
                # 绘制所有内点
                for x, y in zip(xs_in, ys_in):
                    cv2.circle(gn_iter_viz, (int(x), int(y)), 1, (0, 255, 0), -1)
                
                # 绘制当前迭代的圆
                cv2.circle(gn_iter_viz, (int(hcx), int(hcy)), int(hr), (0, 255, 255), 3)
                cv2.circle(gn_iter_viz, (int(hcx), int(hcy)), 5, (0, 0, 255), -1)
                
                # 计算变化量
                if idx > 0:
                    prev_cx, prev_cy, prev_r = history[idx-1]
                    delta_c = np.hypot(hcx - prev_cx, hcy - prev_cy)
                    delta_r = abs(hr - prev_r)
                else:
                    delta_c = 0
                    delta_r = 0
                
                # 计算与真值的误差
                error = np.hypot(hcx - GT_CX, hcy - GT_CY)
                
                # 添加迭代信息
                cv2.putText(gn_iter_viz, f"Gauss-Newton Iter {idx}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                cv2.putText((GT_CX, GT_CY), f"Ground Truth", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(gn_iter_viz, f"Center: ({hcx:.2f}, {hcy:.2f})", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(gn_iter_viz, f"Radius: {hr:.2f}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(gn_iter_viz, f"Error to GT: {error:.2f} px", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(gn_iter_viz, f"Delta: C={delta_c:.4f}, R={delta_r:.4f}", (10, 190), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                
                cv2.imwrite(str(debug_dir / f"{timestamp_str}_gn_iter_{idx:03d}.jpg"), gn_iter_viz)

    if debug_vis_img is not None:
        pts = np.column_stack([xs, ys])
        for (x,y), inl in zip(pts, inlier_mask):
            color = (0, 200, 0) if inl else (0, 0, 200)
            cv2.circle(debug_vis_img, (int(x), int(y)), 1, color, -1)
        
        icx, icy, ir = int(round(cx_ref)), int(round(cy_ref)), int(round(r_ref))
        cv2.circle(debug_vis_img, (icx, icy), ir, (0, 255, 255), 2)
        cv2.circle(debug_vis_img, (icx, icy), 4, (0, 0, 255), -1)
        
        # 在调试图像上添加最终结果信息
        cv2.putText(debug_vis_img, f"Final Center: ({cx_ref:.1f}, {cy_ref:.1f})", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(debug_vis_img, f"Final Radius: {r_ref:.1f}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        error = np.hypot(cx_ref - GT_CX, cy_ref - GT_CY)
        cv2.putText(debug_vis_img, f"Error to GT: {error:.2f} px", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 保存Gauss-Newton优化后的最终结果（在原图上）
    if debug_dir is not None and original_frame is not None:
        gn_after_viz = original_frame.copy()
        for x, y in zip(xs_in, ys_in):
            cv2.circle(gn_after_viz, (int(x), int(y)), 1, (0, 255, 0), -1)
        cv2.circle(gn_after_viz, (int(cx_ref), int(cy_ref)), int(r_ref), (0, 255, 255), 3)
        cv2.circle(gn_after_viz, (int(cx_ref), int(cy_ref)), 6, (0, 0, 255), -1)
        
        # 计算优化前后的变化
        delta_c = np.hypot(cx_ref - cx0, cy_ref - cy0)
        delta_r = abs(r_ref - r0)
        error = np.hypot(cx_ref - GT_CX, cy_ref - GT_CY)
        
        cv2.putText(gn_after_viz, "After Gauss-Newton", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(gn_after_viz, f"Final Center: ({cx_ref:.2f}, {cy_ref:.2f})", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(gn_after_viz, f"Final Radius: {r_ref:.2f}", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(gn_after_viz, f"Error to GT: {error:.2f} px", (10, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(gn_after_viz, f"Center Change: {delta_c:.4f}", (10, 190), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(gn_after_viz, f"Radius Change: {delta_r:.4f}", (10, 220), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imwrite(str(debug_dir / f"{timestamp_str}_gn_after.jpg"), gn_after_viz)
        
        # 创建对比图：初始vs最终
        comparison = original_frame.copy()
        # 绘制初始圆（蓝色虚线效果）
        overlay = comparison.copy()
        cv2.circle(overlay, (int(cx0), int(cy0)), int(r0), (255, 0, 0), 3)
        cv2.addWeighted(overlay, 0.3, comparison, 0.7, 0, comparison)
        # 绘制最终圆（黄色实线）
        cv2.circle(comparison, (int(cx_ref), int(cy_ref)), int(r_ref), (0, 255, 255), 3)
        
        cv2.putText(comparison, "Blue: Initial, Yellow: Final", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(debug_dir / f"{timestamp_str}_gn_comparison.jpg"), comparison)

    return cx_ref, cy_ref, r_ref


# ==========================================
# Part 2: 物理管道重建类 (包含后处理)
# ==========================================

class PhysicalPipeReconstructor:
    def __init__(self, 
                 pipe_diameter_mm=20.0,   
                 camera_speed_mm_s=20.0,  
                 scan_line_ratio=0.5,     
                 W=1000,                  
                 H=500,
                 debug_mode=False,
                 outlier_thresh=15.0,
                 flip_vertical=True):
        
        self.D = pipe_diameter_mm
        self.V = camera_speed_mm_s
        self.scan_line_ratio = scan_line_ratio
        
        self.W = W
        self.H = H
        self.debug_mode = debug_mode
        self.outlier_thresh = outlier_thresh
        self.flip_vertical = flip_vertical
        
        self.debug_dir = Path("debug_output")
        if self.debug_mode:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        self.circle_x = None 
        self.circle_y = None
        self.r_max = 0
        self.r_min = 0
        self.map_x = None
        self.map_y = None
        self.initialized = False

    def _save_debug_image(self, name, img):
        if self.debug_mode and img is not None:
            path = self.debug_dir / name
            cv2.imwrite(str(path), img)

    def _detect_single_frame(self, frame, timestamp_str="init"):
        if frame is None: return None

        # 创建该帧的专用调试文件夹
        frame_debug_dir = self.debug_dir / f"frame_{timestamp_str}"
        frame_debug_dir.mkdir(parents=True, exist_ok=True)

        # 1. 保存原图
        orig_img = frame.copy()
        self._save_debug_image(f"{timestamp_str}_01_orig.jpg", orig_img)
        cv2.imwrite(str(frame_debug_dir / "01_original.jpg"), orig_img)

        # 2. 预处理
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
        
        # 保存灰度图
        cv2.imwrite(str(frame_debug_dir / "02_gray.jpg"), gray)
        
        blurred = cv2.GaussianBlur(gray, (35, 35), 0)
        cv2.imwrite(str(frame_debug_dir / "03_blurred.jpg"), blurred)
        self._save_debug_image(f"{timestamp_str}_02_blur.jpg", blurred)

        # 3. 阈值分割 - 可视化阈值计算
        min_val = np.min(blurred)
        mean_val = np.mean(blurred)
        thresh_val = min_val + (mean_val - min_val) * 0.6
        
        # 创建直方图可视化
        hist = cv2.calcHist([blurred], [0], None, [256], [0, 256])
        hist_viz = np.zeros((300, 512, 3), dtype=np.uint8)
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        for i in range(1, 256):
            cv2.line(hist_viz, (i*2, 300), (i*2, 300 - int(hist[i])), (255, 255, 255), 1)
        cv2.line(hist_viz, (int(thresh_val*2), 300), (int(thresh_val*2), 0), (0, 0, 255), 2)
        cv2.putText(hist_viz, f"Threshold: {thresh_val:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(str(frame_debug_dir / "04_histogram.jpg"), hist_viz)
        
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
        cv2.imwrite(str(frame_debug_dir / "05_binary.jpg"), binary)
        self._save_debug_image(f"{timestamp_str}_03_binary.jpg", binary)

        # 4. 连通域分析可视化
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        # 创建彩色标签图
        label_viz = np.zeros((*binary.shape, 3), dtype=np.uint8)
        for i in range(1, num_labels):
            color = np.random.randint(0, 255, 3).tolist()
            label_viz[labels == i] = color
        cv2.imwrite(str(frame_debug_dir / "06_labels.jpg"), label_viz)
        
        if num_labels < 2:
            return None

        # 按面积排序并选择目标区域
        areas = stats[1:, cv2.CC_STAT_AREA]
        sorted_indices = np.argsort(areas)
        target_idx = sorted_indices[-1] + 1  # +1 because stats[0] is background
        
        # 创建面积统计图
        area_viz = np.zeros((400, 600, 3), dtype=np.uint8)
        for i, area in enumerate(areas, 1):
            bar_height = int(area * 300 / max(areas))
            color = (0, 255, 0) if i == target_idx else (128, 128, 128)
            cv2.rectangle(area_viz, (i*30, 350-bar_height), (i*30+20, 350), color, -1)
            cv2.putText(area_viz, str(i), (i*30, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(area_viz, f"Selected: {target_idx}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imwrite(str(frame_debug_dir / "07_area_stats.jpg"), area_viz)
        
        clean_mask = (labels == target_idx).astype(np.uint8) * 255
        cv2.imwrite(str(frame_debug_dir / "08_clean_mask.jpg"), clean_mask)
        self._save_debug_image(f"{timestamp_str}_04_mask.jpg", clean_mask)

        # 5. 边缘提取
        edges = cv2.Canny(clean_mask, 50, 150)
        _, ebin = cv2.threshold(edges, 10, 255, cv2.THRESH_BINARY)
        cv2.imwrite(str(frame_debug_dir / "09_edges.jpg"), ebin)
        
        # 在原图上叠加边缘
        edge_overlay = frame.copy()
        edge_overlay[ebin > 0] = [0, 0, 255]
        cv2.imwrite(str(frame_debug_dir / "10_edge_overlay.jpg"), edge_overlay)
        
        # 6. 拟合（使用带可视化的版本，传入原图）
        vis_img = frame.copy() if self.debug_mode else None
        result = fit_circle_ransac_refine_with_visualization(
            ebin, debug_vis_img=vis_img, 
            timestamp_str=timestamp_str, 
            debug_dir=frame_debug_dir,
            original_frame=frame  # 传入原图用于可视化
        )
        
        if result:
            cx, cy, r = result
            if self.debug_mode:
                icx, icy, ir = int(cx), int(cy), int(r)
                # 在最终结果图上绘制
                final_viz = frame.copy()
                cv2.line(final_viz, (icx - 20, icy), (icx + 20, icy), (0, 255, 255), 2)
                cv2.line(final_viz, (icx, icy - 20), (icx, icy + 20), (0, 255, 255), 2)
                cv2.circle(final_viz, (icx, icy), ir, (0, 255, 0), 2)
                cv2.circle(final_viz, (icx, icy), 5, (0, 0, 255), -1)
                
                # 添加最终结果信息
                cv2.putText(final_viz, f"Final Result", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(final_viz, f"Center: ({cx:.2f}, {cy:.2f})", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(final_viz, f"Radius: {r:.2f}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(final_viz, f"Ground Truth: ({GT_CX}, {GT_CY})", ( 10, 150), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                
                self._save_debug_image(f"{timestamp_str}_05_result.jpg", final_viz)
                
                cv2.imwrite(str(frame_debug_dir / "11_final_result.jpg"), final_viz)
            return (cx, cy, r)
        else:
            return None

    def _visualize_roi_ring(self, frame, cx, cy, r_min, r_max, save_path):
        """在原图上可视化感兴趣区域的圆环"""
        vis = frame.copy()
        
        # 绘制外圆（红色）
        cv2.circle(vis, (int(cx), int(cy)), int(r_max), (0, 0, 255), 2)
        # 绘制内圆（蓝色）
        cv2.circle(vis, (int(cx), int(cy)), int(r_min), (255, 0, 0), 2)
        # 绘制圆心（绿色）
        cv2.circle(vis, (int(cx), int(cy)), 5, (0, 255, 0), -1)
        
        # 添加说明文字
        cv2.putText(vis, f"ROI Ring", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"Center: ({cx:.1f}, {cy:.1f})", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vis, f"R_min: {r_min:.1f}, R_max: {r_max:.1f}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imwrite(str(save_path), vis)
        return vis

    def _visualize_unwrapped_comparison(self, frame, map_x, map_y, save_path):
        """保存两种插值方法的展开图对比"""
        # 双线性插值
        unwrapped_linear = cv2.remap(
            frame, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        
        # 双三次插值
        unwrapped_cubic = cv2.remap(
            frame, map_x, map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        
        # 创建对比图
        h, w = unwrapped_linear.shape[:2]
        comparison = np.zeros((h, w*2 + 10, 3), dtype=np.uint8)
        
        # 左侧：双线性插值
        comparison[:, :w] = unwrapped_linear
        cv2.putText(comparison, "Bilinear", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 右侧：双三次插值
        comparison[:, w+10:] = unwrapped_cubic
        cv2.putText(comparison, "Bicubic", (w+20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 添加分割线
        cv2.line(comparison, (w+5, 0), (w+5, h), (255, 255, 255), 2)
        
        cv2.imwrite(str(save_path), comparison)
        return comparison

    def _calibrate_center(self, video_path, calibration_times):
        print(f"\n[Calibration] 开始多帧圆心校准 (改进离群过滤)...")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        raw_detections = []
        
        for t in calibration_times:
            frame_idx = int(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret: continue
            
            ts_str = f"calib_T{t:.1f}s"
            result = self._detect_single_frame(frame, timestamp_str=ts_str)
            
            if result:
                u0, v0, r = result
                raw_detections.append({'t': t, 'u': u0, 'v': v0, 'r': r})
                print(f"  - T={t}s: 原始检测 -> Center({u0:.1f}, {v0:.1f}), R={r:.1f}")
        
        cap.release()
        
        if not raw_detections:
            self.circle_x = None 
            return False

        # 离群点过滤
        raw_points = np.array([[d['u'], d['v']] for d in raw_detections])
        if len(raw_points) > 1:
            diff = raw_points[:, np.newaxis, :] - raw_points[np.newaxis, :, :]
            dist_matrix = np.sqrt(np.sum(diff**2, axis=2))
            np.fill_diagonal(dist_matrix, np.inf)
            min_dist_to_others = np.min(dist_matrix, axis=1)
            outlier_mask = min_dist_to_others > 8.0 
            
            valid_indices = np.where(~outlier_mask)[0]
            outlier_indices = np.where(outlier_mask)[0]
        else:
            valid_indices = [0]
            outlier_indices = []

        valid_detections = [raw_detections[i] for i in valid_indices]
        
        if len(valid_detections) == 0:
            print("[Calibration] 错误: 所有点都被过滤，回退到图像中心")
            self.circle_x = None
            return False

        final_us = [d['u'] for d in valid_detections]
        final_vs = [d['v'] for d in valid_detections]
        final_rs = [d['r'] for d in valid_detections]
        
        #使用中位数
        self.circle_x = int(np.median(final_us))
        self.circle_y = int(np.median(final_vs))
        # self.circle_x = int(374)
        # self.circle_y = int(247)

        print(f"[Calibration] 校准成功 (基于 {len(valid_detections)} 帧)")
        print(f"[Calibration] 最终参数: Center({self.circle_x}, {self.circle_y})")
        return True

    def _init_mappings(self, frame_shape):
        h_img, w_img = frame_shape[:2]

        if self.circle_x is None or self.circle_y is None:
            print("[Init]以此回退到图像几何中心")
            # self.circle_y = h_img // 2
            # self.circle_x = w_img // 2
            # self.circle_y = 374
            # self.circle_x = 247
            self.circle_y = 252
            self.circle_x = 371
            
        if self.r_max == 0:
            dist_top = self.circle_y
            dist_bottom = h_img - self.circle_y
            dist_left = self.circle_x
            dist_right = w_img - self.circle_x
            self.r_max = int(min(dist_top, dist_bottom, dist_left, dist_right))
        
        self.r_min = int(self.r_max * 0.45) 
        
        print(f"[Init] 物理模型参数: 直径={self.D}mm, 速度={self.V}mm/s")
        print(f"[Init] 几何参数: Center(row,col)=({self.circle_y},{self.circle_x}), R_max={self.r_max}, R_min={self.r_min}")

        # 生成映射表
        U, V = np.meshgrid(np.arange(self.W), np.arange(self.H))
        theta = U / (self.W - 1) * 2 * np.pi
        r = self.r_min + V / (self.H - 1) * (self.r_max - self.r_min)
        
        self.map_x = (self.circle_x + r * np.cos(theta)).astype(np.float32)
        self.map_y = (self.circle_y + r * np.sin(theta)).astype(np.float32)

        self.initialized = True

    def _add_axis_and_save(self, image_bgr, total_dist_mm, output_filename="calibrated_panorama_with_axis.jpg"):
        """
        后处理：为全景图添加物理坐标轴
        纵轴: 0-360 度 (图像顶部为0度, 底部为360度)
        横轴: 实际距离 (mm)，刻度值真实，密度可调
        """
        print(f"\n[Post-Process] 正在生成带坐标轴的图像...")

        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        h, w, _ = img_rgb.shape
        aspect_ratio = w / h
        fig_h = 6
        fig_w = fig_h * aspect_ratio
        if fig_w > 50:
            fig_w = 50

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.imshow(img_rgb, aspect='auto', extent=[0, total_dist_mm, 0, 360])

        ax.set_xlabel("Distance (mm)", fontsize=20)
        ax.set_ylabel("Angle (degrees)", fontsize=20)
        ax.set_title(f"GMCR-Uncal Unrolled Pipe Panorama (D={self.D}mm, V={self.V}mm/s)", fontsize=20)

        # ---------- 横轴：真实刻度值，只是更密集 ----------
        from matplotlib.ticker import MultipleLocator
        # 根据总长动态选步长，保证标签数量适中（约 20~40 个）
        if total_dist_mm <= 100:
            major_step = 5
        elif total_dist_mm <= 300:
            major_step = 10
        elif total_dist_mm <= 800:
            major_step = 20
        else:
            major_step = 50

        ax.xaxis.set_major_locator(MultipleLocator(major_step))
        ax.xaxis.set_minor_locator(MultipleLocator(major_step / 2))

        # 横轴范围固定为 [0, total_dist_mm]，刻度值就是真实 mm
        ax.set_xlim(0, total_dist_mm)

        ax.set_yticks([0, 90, 180, 270, 360])

        ax.tick_params(axis='both', which='major', labelsize=20)
        ax.tick_params(axis='both', which='minor', labelsize=20)

        ax.grid(True, which='major', linestyle='-', alpha=0.3)
        ax.grid(True, which='minor', linestyle=':', alpha=0.2)

        plt.tight_layout()
        plt.savefig(output_filename, dpi=150)
        plt.close(fig)

        print(f"[Post-Process] 已保存带坐标轴图像: {output_filename}")

    def run(self, video_path, start_time, end_time, output_path, calibration_times=None):
        from pathlib import Path

        # ---------- 解析输出路径 ----------
        if output_path is None:
            panorama_path = Path("calibrated_panorama.jpg")
        else:
            p = Path(output_path)
            # 如果传入的是已存在的目录，或以分隔符结尾，则视为目录
            if p.is_dir() or str(output_path).endswith(("/", "\\")):
                p.mkdir(parents=True, exist_ok=True)
                panorama_path = p / "calibrated_panorama.jpg"
            else:
                # 视为文件路径
                p.parent.mkdir(parents=True, exist_ok=True)
                # 若无后缀，补 .jpg
                if p.suffix == "":
                    p = p.with_suffix(".jpg")
                panorama_path = p

        # 坐标轴图：同目录、同主名 + _with_axis
        axis_path = panorama_path.with_name(panorama_path.stem + "_with_axis" + panorama_path.suffix)

        # 1. 校准
        if calibration_times and len(calibration_times) > 0:
            self._calibrate_center(video_path, calibration_times)
        else:
            self._calibrate_center(video_path, [start_time])

        # 2. 处理
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: 无法打开视频")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        physical_circumference = np.pi * self.D
        pixel_density = self.W / physical_circumference  # px/mm (在展开图的圆周方向)
        mm_per_frame = self.V / fps
        pixels_per_frame = mm_per_frame * pixel_density

        print(f"--- 物理模型计算 ---")
        print(f"每帧移动: {mm_per_frame:.4f} mm")
        print(f'fps: {fps}')
        print(f"每帧像素位移: {pixels_per_frame:.4f} px")

        slice_height = max(1, int(round(pixels_per_frame)))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        curr = start_frame

        slices = []

        while curr <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # 初始化映射表 (利用校准后的参数)
            if not self.initialized:
                self._init_mappings(frame.shape)

                # 保存感兴趣区域圆环可视化
                roi_viz_path = self.debug_dir / "roi_ring_visualization.jpg"
                self._visualize_roi_ring(frame, self.circle_x, self.circle_y,
                                        self.r_min, self.r_max, roi_viz_path)

                # 保存两种插值方法的展开图对比
                unwrapped_comp_path = self.debug_dir / "unwrapped_comparison.jpg"
                self._visualize_unwrapped_comparison(frame, self.map_x, self.map_y, unwrapped_comp_path)

            # Remap 展开
            unwrapped = cv2.remap(
                frame, self.map_x, self.map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            if self.flip_vertical:
                unwrapped = np.flip(unwrapped, axis=0)

            # 转置 & 切片
            curr_transposed = np.transpose(unwrapped, (1, 0, 2))
            h, w = curr_transposed.shape[:2]

            center_x = int(w * self.scan_line_ratio)
            start_col = center_x
            end_col = center_x + slice_height

            if end_col > w:
                end_col = w
                start_col = w - slice_height

            frame_slice = curr_transposed[:, start_col:end_col]

            slices.append(frame_slice)

            if curr % 100 == 0:
                print(f"Processing frame {curr}/{end_frame}...", end='\r')
            curr += 1

        cap.release()

        if not slices:
            print("未提取到图像")
            return

        raw_panorama = np.hstack(slices)

        # 纵横比校正
        total_time = (end_frame - start_frame) / fps
        total_dist_mm = total_time * self.V
        target_width_px = int(total_dist_mm * pixel_density)

        current_h, current_w = raw_panorama.shape[:2]

        print(f"\n--- 最终生成 ---")

        if target_width_px > 0 and current_h > 0:
            final_panorama = cv2.resize(raw_panorama, (target_width_px, current_h),
                                        interpolation=cv2.INTER_LINEAR)

            # 使用解析后的路径保存
            ok = cv2.imwrite(str(panorama_path), final_panorama)
            if ok:
                print(f"已保存: {panorama_path}, 尺寸: {final_panorama.shape}")
            else:
                print(f"保存失败: {panorama_path}")

            # 坐标轴图也传入解析后的路径
            self._add_axis_and_save(final_panorama, total_dist_mm, str(axis_path))
        else:
            print("错误: 生成的图像尺寸无效")

if __name__ == "__main__":
    
    # (GT_CX, GT_CY) = (950, 522)
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/有特点孔视频001/AC023R037_20260131225151.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image1.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 0.5
    # end_t = 12
    # calib_list = [2.5,4.0,4.5,5.5,5.4,6.0,7.0,8.0,9.0]    
    # (GT_CX, GT_CY) = (932, 514)

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/有特点孔视频001/AC037R073_20251223184930.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image2.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 1.5
    # end_t = 16
    # calib_list = [2.5,4.0,4.5,5.5,5.4]   
    
    # (GT_CX, GT_CY) = (932, 518)

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/有特点孔视频001/AC037R074_20251223111451.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image3.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 1
    # end_t = 18
    # calib_list = [2.5,4.0,4.5,5.5,5.4]   

    
    # (GT_CX, GT_CY) = (932, 518)

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms-头尾有缺陷视频-20260304/AC005R003_20260124173519.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image4.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 2
    # end_t = 20
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   
    # (GT_CX, GT_CY) = (932, 518)
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/AC005R021_20260124184502.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image5-1.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 0
    # end_t = 20
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   

    # (519,955)
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC005R009_20260124175818.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image5.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 0
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC005R011_20260124180554.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image6.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 2
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC005R039_20260124195214.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image7.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 2
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC005R041_20260124195946.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image8.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 0
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC006R012_20260124180944.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image9.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 2
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC006R020_20260124184227.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image10.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 2
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/AC005R003_20260124173519.mp4" 
    # output_path="/Users/yangziteng/Documents/project/project_v1/有特点视频及拼接图002/img/image10.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 2
    # end_t = 21
    # calib_list = [4.0,6.5,8.5,10.5,12.5,14.5,16.5,18.5]   

    # (GT_CX, GT_CY) = (932, 518)

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-奥林巴斯内窥镜采集样管视频/30mm-s_ahead.MP4" 
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-60-GMCR.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 1.969
    # end_t = 12
    # calib_list = [2,4,5,6,8,9,10]   

    # (GT_CX, GT_CY) = (932, 518)
    # #Center(374, 247)
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-奥林巴斯内窥镜采集样管视频/40mm-s_ahead.MP4" 
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-40.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 40.0  
    # start_t = 2.06
    # end_t = 9.5
    # calib_list = [3,4,5,6,7,8,9]   
    # (GT_CX, GT_CY) = (932, 518)

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-奥林巴斯内窥镜采集样管视频/50mm-s_ahead.MP4"
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-50.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 50.0  
    # start_t = 1.28
    # end_t = 7.29
    # calib_list = [2,4,5,6,8,9]   
    # (GT_CX, GT_CY) = (932, 518)

    # video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-奥林巴斯内窥镜采集样管视频/60mm-s_ahead.MP4" 
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-60.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 60.0  
    # start_t = 1.5
    # end_t = 6.5
    # calib_list = [2,3,4,4.5,5,6]   

    # (329,604)
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-奥林巴斯内窥镜采集样管视频/2026.04.06-旧标定管视频10-50mms-DR250682/30mms/30_1_ahead.mp4" 
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-30-1.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 1
    # end_t = 14
    # calib_list = [2,4,6,7,8,9]  

    # (549,905)
    # video_path = r"/Users/yangziteng/Desktop/以【学位论文】中期模板/code/data/stitch/calib-3456/30mms-ahead/record_20261219_112711_207.mp4" 
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-30-2.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 0
    # end_t = 15
    # calib_list = [2,4,6,7,8,9]  

    # 897 552
    # video_path = r"/Users/yangziteng/Documents/project/project_v1/30mms/VIDEO_2026_03_31_08_21_46_735.mp4" 
    # output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-30-3.jpg"
    # PIPE_DIAMETER = 17.73   
    # CAMERA_SPEED = 30.0  
    # start_t = 0
    # end_t = 14
    # calib_list = [2,4,6,7,8,9]  
    
    (GT_CX, GT_CY) = (932, 518)
    video_path = r"/Users/yangziteng/Documents/project/project_v1/2025.12.01-奥林巴斯内窥镜采集样管视频/2026.04.06-旧标定管视频10-50mms-DR250682/50mms/50_1_ahead.mp4" 
    output_path = "/Users/yangziteng/Documents/project/project_v1/2025.12.01-OLS内窥镜采集样管视频/calibrated_panorama_with_axis-30-4.jpg"
    PIPE_DIAMETER = 17.73   
    CAMERA_SPEED = 50.0  
    start_t = 0
    end_t = 11
    calib_list = [2,4,6,7,8,9]  

    reconstructor = PhysicalPipeReconstructor(
        pipe_diameter_mm=PIPE_DIAMETER,
        camera_speed_mm_s=CAMERA_SPEED,
        scan_line_ratio=0.5,
        W=3000,
        H=1000,
        debug_mode=True,
        flip_vertical=True
    )
    
    reconstructor.run(video_path, start_t, end_t,output_path=output_path, calibration_times=calib_list)        

#笔记：拼接：ex_all  检测：gpt直接输出检测，给模版  标签：ex_add_tag