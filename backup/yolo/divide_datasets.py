import os
import shutil
import random

def main():
    # 数据存放目录
    path = 'herb/'
    # 创建train和val空目录
    new_folder_train = path + 'train'
    new_folder_val = path + 'val'
    os.makedirs(new_folder_train)
    os.makedirs(new_folder_val)

    # 在train和val目录下分别创建5个空目录
    class_list = ['baihe', 'dangshen', 'gouqi', 'huaihua', 'jinyinhua']

    for i in class_list:
        path = 'herb/train/'
        path = path + i
        os.makedirs(path)
    for i in class_list:
        path = 'herb/val/'
        path = path + i
        os.makedirs(path)


    # 按照9：1的比例划分数据集
    for i in class_list:
        src_dir = 'herb/'
        dst_dir1 = 'herb/train/'
        dst_dir2 = 'herb/val/'

        src_dir = src_dir + i
        dst_dir1 = dst_dir1 + i
        dst_dir2 = dst_dir2 + i

        os.makedirs(dst_dir1,exist_ok=True)
        os.makedirs(dst_dir2,exist_ok=True)

        files = [os.path.join(src_dir, f) for f in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, f))]

        num_files = len(files)
        num_files1 = int(num_files * 0.9)
        num_files2 = num_files - num_files1

        random.shuffle(files)

        for i in range(num_files1):
            shutil.copy(files[i], dst_dir1)
        for i in range(num_files2):
            shutil.copy(files[i], dst_dir2)

if __name__== '__main__':
    main()