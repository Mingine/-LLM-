from ultralytics import YOLO
from pydantic import BaseModel, Field
import re
def extract_image_path(text, image_extensions=['jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'tif']):

    index = text.find('file://')
    if index != -1:
        text = text[index + len('file://'):]

    pattern = r'([\w\s./()-]*\.(' + '|'.join(re.escape(ext) for ext in image_extensions) + r'))'
    matches = re.findall(pattern, text)
    if matches:
        return matches[0][0]
    else:
        return None

def cm_herb_recognition(path):
    path = extract_image_path(path)
    model = YOLO("/root/autodl-tmp/CM_Chat/yolo/runs/classify/train/weights/best.pt")
    results = model.predict(source=path)
    dic = {"0": "百合", "1": "党参", "2": "枸杞", "3": "槐花", "4": "金银花"}
    value = results[0].probs.top1
    herb_name = dic[str(value)]
    ans = '这幅图像中的中药材是：'+herb_name
    return ans

class RecognitionInput(BaseModel):
    location: str = Field(description="The image to be recognition")

