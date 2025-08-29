# Image Stitcher App
### Install required packages:
Under the image stitcher app's directory
```
pip install -r requirements.txt
```

### Run the program:
```python
python main.py
```

### Project Components
* ```main.py```: Main component of this project, contains all UI class definitions.
* ```ui.kv```: Front-end design of the UI classes in `main.py`.
* ```Stitcher.py```: Contains image stitcher class definition of this project.
* ```MultibandBlender.py```: Contains Multiband Blender class definition of this project.
* ```utils.py```: Contains multiple helper functions, such as load files, show image, get user selected file type.
* ```adobe_panoramas``` folder: Contains of Adobe's Panoramas dataset, source of the "Example Image Set".
  * Download from **Testing Images Download Link** section.
* ```images``` folder: Contains images for front-end, such as images for each example of Adobe's Panoramas Dataset.
* ```out``` folder: Output folder of stitching results. 
  * `images` for user-selected images stitching result.
  * `video` for user-selected video stitching result.
  * `middle` for stitching result of every image before final result.
* ```testdata``` folder: Testing images and videos for user-selected images and user-selected video stitching function in this project.
  * Download from **Testing Images Download Link** section.

### Test Images Download Link (Baidu Net Disk):
Download the two folders here and put them under this project's directory.

Link: https://pan.baidu.com/s/1bKtwfvOpvc1znFAyyOgiwQ 
Code: ikkt

