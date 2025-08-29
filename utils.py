import cv2
import matplotlib.pyplot as plt
import glob
from PIL import Image
import mimetypes

def show(title, im):
    plt.figure()
    plt.title(title)
    plt.imshow(im)
    # plt.xticks([]), plt.yticks([])
    plt.show()


def load_example_images(name):
    dataDir = f"adobe_panoramas/adobe_panoramas/data/{name}"
    image_list = []
    for filename in glob.glob(dataDir + '/*.png'):
        im = Image.open(filename)
        image_list.append(im.filename)

    imgs = []
    for i in range(len(image_list)):
        imgs.append(cv2.imread(image_list[i]))
        #imgs[i]=cv2.resize(imgs[i],(0,0),fx=0.4,fy=0.4)
    
    return imgs


def sort_middle(imgs):
    sort = []
    mid = len(imgs)//2
    inx = mid
    sort = [imgs[inx]]
    for i in range(1, len(imgs)+1):
        if inx <= mid:    
            inx += i
            # print(inx)
            if inx < len(imgs):
                sort.append(imgs[inx])
        elif inx > mid:
            inx -= i
            # print(inx)
            if inx >= 0:
                sort.append(imgs[inx])

    return sort

def get_media_type(filename):
    mimetypes.init()
    mimestart = mimetypes.guess_type(filename)[0]
    try:
        return mimestart.split('/')[0]
    except Exception:
        return "None"
