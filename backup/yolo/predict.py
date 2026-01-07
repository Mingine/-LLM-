from ultralytics import YOLO
model = YOLO("runs/classify/train/weights/best.pt")

if __name__ == '__main__':
    Folder_list = ['baihe', 'dangshen', 'gouqi', 'huaihua', 'jinyinhua']
    for i in Folder_list:
        path = 'herb/val/'
        path = path + i
        results = model.predict(source = path,
                        save = True,
                        save_conf = True,
                        save_txt = True)