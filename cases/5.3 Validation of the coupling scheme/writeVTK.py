import os
import pyvista as pv
import numpy as np
import argparse


# 定义函数，用于从文件名中提取时间信息
def extract_time_from_filename(filename):
    # 假设时间步是文件名前面的数字部分，如 "64800_output.txt"
    time_str = filename.split("_")[0]  # 提取下划线前的数字部分
    return int(time_str)  # 转换为整数


def write_pvd_file(file_path, vtk_files, time_steps):
    pvd_filename = os.path.join(file_path, "solid_output.pvd")

    with open(pvd_filename, 'w') as f:
        # 写入 PVD 文件头
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <Collection>\n')

        # 写入每个时间步的信息
        for vtk_file, time_step in zip(vtk_files, time_steps):
            f.write(f'    <DataSet timestep="{time_step}" group="" part="0" file="{os.path.basename(vtk_file)}"/>\n')

        # 结束 PVD 文件
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')

    print(f"Saved PVD file: {pvd_filename}")


# 定义函数，用于将文本文件转换为 VTK 文件
def txt_to_vtk(txt_file, vtk_file, time_step):
    # 读取数据文件
    data = np.loadtxt(txt_file)

    # 提取散点坐标 (x, y)，假设 z 坐标为 0
    points = np.column_stack((data[:, 0], data[:, 1], np.zeros(data.shape[0])))

    # 提取速度分量 (u, v)
    velocity = np.column_stack((data[:, 2], data[:, 3], np.zeros(data.shape[0])))

    # 提取温度和 damage 数据
    temperature = data[:, 4]


    # 创建点云数据（PolyData）
    point_cloud = pv.PolyData(points)

    # 将速度、温度和 damage 数据添加到点云的点数据中
    point_cloud['velocity'] = velocity
    point_cloud['temperature'] = temperature
    if data.shape[1] > 5:
        damage = data[:, 5]
        point_cloud['damage'] = damage

    # # 添加时间数据作为一个属性
    # point_cloud['time_step'] = np.full(data.shape[0], time_step)

    # 将点云数据写入 VTK 文件
    point_cloud.save(vtk_file)


# 定义函数，遍历文件夹中的所有文本文件并转换为带时间序列的 VTK 文件
def convert_folder_txt_to_vtk_time_series(input_path, output_path):

    vtk_files = []
    time_steps = []
    # 遍历文件夹中的所有文件
    for filename in sorted(os.listdir(input_path)):
        # 如果文件是以 .txt 结尾的
        if filename.endswith(".txt"):
            txt_file = os.path.join(input_path, filename)

            # 从文件名中提取时间步
            try:
                time_step = int(filename.split("_")[0])
            except:
                continue

            time_steps.append(time_step)

            # 生成与原文件名相关的 VTK 文件名
            vtk_file = os.path.join(output_path, filename.replace(".txt", f".vtp"))

            vtk_files.append(vtk_file)

            # 将该 .txt 文件转换为 .vtk 文件，时间步 time_step 作为时间信息
            txt_to_vtk(txt_file, vtk_file, time_step)
            print(f"Converted {txt_file} to {vtk_file} with time step {time_step}")

    # 按时间步排序
    sorted_indices = np.argsort(time_steps)
    vtk_files_sorted = [vtk_files[i] for i in sorted_indices]
    time_steps_sorted = [time_steps[i] for i in sorted_indices]
    write_pvd_file(output_path, vtk_files_sorted, time_steps_sorted)


# # 指定文件夹路径
# folder_path = r"D:\WorkSpace\Julia\KitPD.jl-main\example\heart_whole"
# input_path = os.path.join(folder_path, "solid")
# output_path = os.path.join(folder_path, "solid_vtk")
#
# if not os.path.exists(output_path):
#     os.makedirs(output_path, exist_ok=True)
#
# # 执行转换
# convert_folder_txt_to_vtk_time_series(input_path, output_path)

# 主函数
def main():
    parser = argparse.ArgumentParser(description="Convert TXT files to VTK and generate a PVD file.")
    parser.add_argument('folder_path', type=str, help="Path to the folder containing TXT files.")
    args = parser.parse_args()
    input_path = os.path.join(args.folder_path, "solid")
    output_path = os.path.join(args.folder_path, "solid_vtk")
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    # 转换文件夹中的所有TXT文件为VTK，并生成PVD文件
    convert_folder_txt_to_vtk_time_series(input_path, output_path)


if __name__ == "__main__":
    main()
