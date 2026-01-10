import os
import pyvista as pv
import numpy as np
import argparse


def extract_time_from_filename(filename):
    time_str = filename.split("_")[0]
    return int(time_str)


def write_pvd_file(file_path, vtk_files, time_steps):
    pvd_filename = os.path.join(file_path, "solid_output.pvd")

    with open(pvd_filename, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <Collection>\n')

        for vtk_file, time_step in zip(vtk_files, time_steps):
            f.write(f'    <DataSet timestep="{time_step}" group="" part="0" file="{os.path.basename(vtk_file)}"/>\n')

        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')

    print(f"Saved PVD file: {pvd_filename}")


def txt_to_vtk(txt_file, vtk_file, time_step):
    data = np.loadtxt(txt_file)

    points = np.column_stack((data[:, 0], data[:, 1], np.zeros(data.shape[0])))

    velocity = np.column_stack((data[:, 2], data[:, 3], np.zeros(data.shape[0])))

    temperature = data[:, 4]


    point_cloud = pv.PolyData(points)

    point_cloud['velocity'] = velocity
    point_cloud['temperature'] = temperature
    if data.shape[1] > 5:
        damage = data[:, 5]
        point_cloud['damage'] = damage

    # point_cloud['time_step'] = np.full(data.shape[0], time_step)

    point_cloud.save(vtk_file)


def convert_folder_txt_to_vtk_time_series(input_path, output_path):

    vtk_files = []
    time_steps = []

    for filename in sorted(os.listdir(input_path)):
        if filename.endswith(".txt"):
            txt_file = os.path.join(input_path, filename)

            try:
                time_step = int(filename.split("_")[0])
            except:
                continue

            time_steps.append(time_step)

            vtk_file = os.path.join(output_path, filename.replace(".txt", f".vtp"))

            vtk_files.append(vtk_file)

            txt_to_vtk(txt_file, vtk_file, time_step)
            print(f"Converted {txt_file} to {vtk_file} with time step {time_step}")

    sorted_indices = np.argsort(time_steps)
    vtk_files_sorted = [vtk_files[i] for i in sorted_indices]
    time_steps_sorted = [time_steps[i] for i in sorted_indices]
    write_pvd_file(output_path, vtk_files_sorted, time_steps_sorted)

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
