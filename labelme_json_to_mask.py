import json
import os
import cv2
import numpy as np
from pathlib import Path

def create_mask_and_viz_from_json(json_file, mask_output_path, viz_output_path, image_dir):
    """
    根据 Labelme JSON 文件生成二值 Mask 图像，并在原图上绘制轮廓。
    
    Args:
        json_file (Path): JSON 文件路径。
        mask_output_path (Path): 输出 Mask 图像路径。
        viz_output_path (Path): 输出可视化图像路径。
        image_dir (Path): 原图所在目录，用于读取原图。
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取图像尺寸
        height = data.get('imageHeight')
        width = data.get('imageWidth')
        image_path_in_json = data.get('imagePath')
        
        # 尝试读取原图
        original_image = None
        # 1. 尝试直接从 JSON 中的 imagePath 读取 (如果是相对路径)
        if image_path_in_json:
            potential_path = image_dir / os.path.basename(image_path_in_json)
            if potential_path.exists():
                original_image = cv2.imread(str(potential_path))
        
        # 2. 如果失败，尝试使用 JSON 文件名同名的图片 (支持常见后缀)
        if original_image is None:
            for ext in ['.jpg', '.png', '.jpeg', '.bmp']:
                potential_path = image_dir / (json_file.stem + ext)
                if potential_path.exists():
                    original_image = cv2.imread(str(potential_path))
                    break
        
        if original_image is None:
            print(f"Warning: 无法找到对应的原图，将只生成 Mask，跳过可视化。JSON: {json_file.name}")
            # 如果没有原图，创建一个空白图用于可视化（可选，或者直接跳过可视化）
            # 这里我们选择跳过可视化，只生成 Mask
        
        if height is None or width is None:
            if original_image is not None:
                height, width = original_image.shape[:2]
            else:
                print(f"Warning: JSON 文件 {json_file.name} 中缺少图像尺寸信息且无原图，跳过。")
                return

        # 创建空白 Mask (单通道，黑色背景)
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # 准备可视化图像 (如果原图存在则复制，否则跳过)
        viz_image = original_image.copy() if original_image is not None else None
        
        # 遍历所有标注形状
        for shape in data.get('shapes', []):
            points = shape.get('points')
            shape_type = shape.get('shape_type', 'polygon') # 默认为多边形
            
            if not points:
                continue
            
            points = np.array(points, dtype=np.int32)
            
            # 1. 绘制 Mask (填充白色)
            if shape_type == 'polygon' or shape_type == 'linestrip':
                cv2.fillPoly(mask, [points], 255)
            elif shape_type == 'circle':
                if len(points) == 2:
                    center = tuple(points[0])
                    radius = int(np.linalg.norm(points[0] - points[1]))
                    cv2.circle(mask, center, radius, 255, -1)
            elif shape_type == 'rectangle':
                if len(points) == 2:
                    pt1 = tuple(points[0])
                    pt2 = tuple(points[1])
                    cv2.rectangle(mask, pt1, pt2, 255, -1)
            
            # 2. 绘制可视化 (绘制轮廓)
            if viz_image is not None:
                # 使用红色绘制轮廓，线宽为2
                color = (0, 0, 255) 
                thickness = 2
                
                if shape_type == 'polygon' or shape_type == 'linestrip':
                    cv2.polylines(viz_image, [points], isClosed=True, color=color, thickness=thickness)
                elif shape_type == 'circle':
                    if len(points) == 2:
                        center = tuple(points[0])
                        radius = int(np.linalg.norm(points[0] - points[1]))
                        cv2.circle(viz_image, center, radius, color, thickness)
                elif shape_type == 'rectangle':
                    if len(points) == 2:
                        pt1 = tuple(points[0])
                        pt2 = tuple(points[1])
                        cv2.rectangle(viz_image, pt1, pt2, color, thickness)

        # 保存 Mask
        cv2.imwrite(str(mask_output_path), mask)
        # print(f"Saved mask: {mask_output_path.name}")
        
        # 保存可视化图像
        if viz_image is not None:
            cv2.imwrite(str(viz_output_path), viz_image)
            # print(f"Saved viz: {viz_output_path.name}")
        
    except Exception as e:
        print(f"Error processing {json_file.name}: {e}")

def process_dataset(json_dir, image_dir, mask_subdir='masks', viz_subdir='visualizations'):
    """
    处理指定的数据集文件夹。
    """
    json_path = Path(json_dir)
    image_path = Path(image_dir)
    
    if not json_path.exists():
        print(f"Error: JSON 文件夹不存在: {json_dir}")
        return
    
    if not image_path.exists():
        print(f"Error: 图像文件夹不存在: {image_dir}")
        return

    # 创建输出目录
    mask_output_dir = image_path / mask_subdir
    mask_output_dir.mkdir(parents=True, exist_ok=True)
    
    viz_output_dir = image_path / viz_subdir
    viz_output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n开始处理文件夹: {json_dir}")
    print(f"Mask 输出目录: {mask_output_dir}")
    print(f"可视化输出目录: {viz_output_dir}")
    
    # 获取所有 JSON 文件
    json_files = list(json_path.glob('*.json'))
    if not json_files:
        print(f"Warning: 在 {json_dir} 中未找到 JSON 文件。")
        return

    count = 0
    for json_file in json_files:
        mask_filename = json_file.stem + '.png'
        viz_filename = json_file.stem + '_viz.jpg' # 可视化通常存为 jpg
        
        mask_file = mask_output_dir / mask_filename
        viz_file = viz_output_dir / viz_filename
        
        create_mask_and_viz_from_json(json_file, mask_file, viz_file, image_path)
        count += 1
        
    print(f"处理完成，共处理 {count} 个文件。\n")

if __name__ == "__main__":
    # 配置两组数据路径
    datasets = [
        {
            "json_dir": "/Users/yangziteng/Desktop/以【学位论文】中期模板/code/data/raw/labelme_json_30mm",
            "image_dir": "/Users/yangziteng/Desktop/以【学位论文】中期模板/code/data/raw/crops_for_labelme"
        },
        # {
        #     "json_dir": "/Users/bytedance/Desktop/work/30mm_02_abnormal_labels",
        #     "image_dir": "/Users/bytedance/Desktop/work/30mm_02_abnormal"
        # }
    ]
    
    for dataset in datasets:
        process_dataset(
            json_dir=dataset["json_dir"], 
            image_dir=dataset["image_dir"],
            mask_subdir="masks",
            viz_subdir="visualizations" # 新建可视化文件夹名称
        )
