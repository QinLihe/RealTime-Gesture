import zipfile
import tarfile
import os

# 如果是zip文件
def extract_zip(file_path, extract_to='./原始数据'):
    with zipfile.ZipFile(file_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"文件已解压到 {extract_to}")

# 使用示例
file_path = './archive.zip'  # 替换为你的文件路径
extract_zip(file_path)