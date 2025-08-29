from enum import auto
from kivy.app import App
from kivy.lang import Builder
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.uix.popup import Popup
from kivy.uix.label import Label
from kivy.properties import ObjectProperty

import cv2
from utils import load_example_images, sort_middle, get_media_type
from Stitcher import Stitcher


class WindowManager(ScreenManager):
    pass


class MainMenu(Screen):
    pass
    

class ExampleImagesWindow(Screen):
    is_multiband_blending = False

    def on_stitch_example(self, instance):
        text = instance.text.replace(" ", "")
        text = text.lower()
        print(f"Stitch {text}!")

        imgs = load_example_images(text)

        # If no folder or folder doesn't have any image.
        if len(imgs) == 0:
            popup = MessageDialog("No Image Found",
                                    f'No image is found for this example!\nMake sure there is image in "adobe_panoramas/adobe_panoramas/data/{text}"',
                                    (600,200))
            popup.open()
            return
        

        stitcher = Stitcher()
        result = stitcher.stitch_imgs(sort_middle(imgs), ExampleImagesWindow.is_multiband_blending)
        cv2.imwrite('out/images/image_stitching_result.png', result)

        popup = MessageDialog('Stitching Complete', 
                        'Your Panorama is ready!', 
                        (400,200))
        popup.open()
        
    def on_select_blender(self, instance, is_active, is_multiband_blending):
        if is_active:
            ExampleImagesWindow.is_multiband_blending = is_multiband_blending


class ImageChooserWindow(Screen):
    is_multiband_blending = False
    img_paths = []
    def select(self, filenames):
        try: 
            ImageChooserWindow.img_paths = filenames
        except Exception as e:
            print(e)
    
    def stitch_images(self):
        # Check selected file type
        for path in ImageChooserWindow.img_paths:
            if get_media_type(path) != "image":
                # Dialog
                popup = MessageDialog('Invalid Image Detected', 
                        'The image stitched should be all valid images!', 
                        (400,200))
                popup.open()
                return
           
        if len(ImageChooserWindow.img_paths) < 2:
            popup = MessageDialog('Not Enough Images', 
                            'Choose at least 2 images to perform the stitching!', 
                            (400,200))
            popup.open()
            return

        stitcher = Stitcher()
        imgs = []
        for i in range(len(ImageChooserWindow.img_paths)):
            imgs.append(cv2.imread(ImageChooserWindow.img_paths[i]))
        result = stitcher.stitch_imgs(sort_middle(imgs), ImageChooserWindow.is_multiband_blending)

        popup = MessageDialog('Stitching Complete', 
                        'Your Panorama is ready!', 
                        (400,200))
        popup.open()

        cv2.imwrite('out/images/image_stitching_result.png', result)

    def on_select_blender(self, instance, is_active, is_multiband_blending):
        if is_active:
            ImageChooserWindow.is_multiband_blending = is_multiband_blending


class VideoChooserWindow(Screen):
    is_multiband_blending = False
    video_path = ""
    def select(self, filenames):
        try: 
            VideoChooserWindow.video_path = filenames[0]
        except Exception as e:
            print(e)
    
    def stitch_images(self):
        # Check selected file type
        if VideoChooserWindow.video_path == "":
            popup = MessageDialog('No Video Chosen', 
                            'Choose 1 video file to perform stitching!', 
                            (400,200))
            popup.open()
            return
        elif get_media_type(VideoChooserWindow.video_path) != "video":
            # Dialog
            popup = MessageDialog(title='Invalid Video Type Detected', 
                    content=Label(text='Choose a valid video file!'), 
                    size_hint=(None, None), size=(400,200))
            popup.open()
            return

        cap = cv2.VideoCapture(VideoChooserWindow.video_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
                
            else:
                break

        cap.release()

        stitcher = Stitcher()
        result = stitcher.stitch_imgs(sort_middle(frames[::20]), VideoChooserWindow.is_multiband_blending)

        popup = MessageDialog('Stitching Complete', 
                        'Your Panorama is ready!', 
                        (400,200))
        popup.open()

        cv2.imwrite('out/video/video_stitching_result.png', result)

    def on_select_blender(self, instance, is_active, is_multiband_blending):
        if is_active:
            VideoChooserWindow.is_multiband_blending = is_multiband_blending


class MessageDialog(Popup):
    content = ObjectProperty()
    hint = ObjectProperty()

    def __init__(self, title, content, size, auto_dismiss=True):
        super(MessageDialog, self).__init__()
        self.title = title
        self.ids.content.text = content
        self.auto_dismiss = auto_dismiss
        # self.ids.content.bind(size=self.ids.content.setter('text_size'))
        self.size = size

        if not auto_dismiss:
            self.ids.hint.text = ""


class ImageStitcherApp(App):
    def build(self):
        return Builder.load_file("ui.kv")


if __name__ == '__main__':
    ImageStitcherApp().run()
