import numpy as np
import cv2
from MultibandBlender import MultibandBlender
from utils import show
from datetime import datetime


class Stitcher:
    def _convert_to_cylinder_coordinates(self, x, y, center, f):
        xt = (f * np.tan( (x - center[0]) / f ) ) + center[0]
        yt = ((y - center[1]) / np.cos( (x - center[0]) / f ) ) + center[1]
        
        return xt, yt
    
    def _project_to_cylinder(self, img):
        h, w = img.shape[:2]
        center = [w // 2, h // 2]
        f = 1000
        
        img_cylinder = np.zeros(img.shape)
        
        coordinates =  np.concatenate(np.rollaxis(np.indices(img.shape[:2]), 0, len(img.shape[:2])+1))
        x = coordinates[:, 1]
        y = coordinates[:, 0]
        
        # Map to cylinder coordinates
        x_cylinder, y_cylinder = self._convert_to_cylinder_coordinates(x, y, center, f)

        x_cylinder_int = x_cylinder.astype('int')
        y_cylinder_int = y_cylinder.astype('int')

        # Filter points that are not in the frame anymore
        condition = (0 <= x_cylinder_int) & (x_cylinder_int <= w-2) & (0 <= y_cylinder_int) & (y_cylinder_int <= h-2) 
        x = x[condition]
        y = y[condition]
        
        x_cylinder = x_cylinder[condition]
        y_cylinder = y_cylinder[condition]

        x_cylinder_int = x_cylinder_int[condition]
        y_cylinder_int = y_cylinder_int[condition]

        # Bilinear interpolation
        dx = x_cylinder - x_cylinder_int
        dy = y_cylinder - y_cylinder_int

        weight_top_left = (1.0 - dx) * (1.0 - dy)
        weight_top_right = dx * (1.0 - dy)
        weight_bottom_left = (1.0 - dx) * (dy)
        weight_bottom_right = dx * dy
        
        img_cylinder[y, x, :] = (weight_top_left[:, np.newaxis] * img[y_cylinder_int, x_cylinder_int, :]) + \
                                        (weight_top_right[:, np.newaxis] * img[y_cylinder_int, x_cylinder_int + 1, :]) + \
                                        (weight_bottom_left[:, np.newaxis] * img[y_cylinder_int + 1, x_cylinder_int, :]) + \
                                        (weight_bottom_right[:, np.newaxis] * img[y_cylinder_int + 1, x_cylinder_int + 1, :])

        # Remove black area on both sides near the edges
        img_cylinder = img_cylinder[:, min(x) : -min(x)]

        return img_cylinder, x-min(x), y

    def find_good_matches(self, img1, img2):
        """
        Find good matches between the first and the second image

        Parameters
        ----------
        img1 : nd array
            image representation in nd array.
        img2 : nd array
            image representation in nd array.

        Returns
        -------
        kp1 : nd array
            Key points of img1.
        kp2 : nd array
            Key points of img2.
        good : list
            A list of good matches found between img1 and img2.

        """
        sift = cv2.SIFT_create()
    
        img1_gray = cv2.cvtColor(img1.astype('uint8'), cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2.astype('uint8'), cv2.COLOR_BGR2GRAY)
        kp1, des1 = sift.detectAndCompute(img1_gray, None)
        kp2, des2 = sift.detectAndCompute(img2_gray, None)

        FLANN_INDEX_KDTREE = 0
        index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
        search_params = dict(checks = 50)

        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        matches = matcher.knnMatch(des1, des2, k=2)
        
        # Store all the good matches as per Lowe's ratio test.
        good = []
        for m,n in matches:
            if m.distance < 0.75*n.distance:
                good.append(m)
        
        return kp1, kp2, good


    def compute_homography_matrix(self, kp1, kp2, good):
        """
        Compute the homograph matrix for 
        transforming img2 to overlap with img1

        Parameters
        ----------
        kp1 : nd array
            Key points of the first image,
            obtained from SIFT.
        kp2 : nd array
            Key points of the second image
            obtained from SIFT.
        good : python list
            All the good matching pairs of 
            the first and the second image.

        Returns
        -------
        nd array
            The homography matrix.
        bool
            Whether the operation is success or not.

        """
        if len(good) < 6:
            print(f"{len(good)} Good Matches is not enough!")
            return None, False
        
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])
        
        M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 4.0)
        
        return M, True


    def get_new_frame(self, img1, img2, homography_matrix):
        """
        Compute the new frame size for overlapping the two images,
        and update homography matrix
        
        Parameters
        ----------
        img1 : nd array
            Image representation in nd array.
        img2 : nd array
            Image representation in nd array.
        homography_matrix : nd array
            The homography matrix for transforming img2.

        Returns
        -------
        list
            The shape [height, width] of new frame.
        Correction : list
            The increased [height, width] for fitting transformed img2.
        HomographyMatrix : nd array
            The updated homography matrix after increasing frame size.

        """
        (h, w) = img2.shape[:2]
        
        # Original corners in 3d projection format
        # [[x1, x2, x3, x4], [y1, y2, y3, y4], [1, 1, 1, 1]]
        original_corners_3d = np.array([[0, w - 1, w - 1, 0],
                                [0, 0, h - 1, h - 1],
                                [1, 1, 1, 1]])
        
        # Corners after transformation with homography matrix
        corners_3d_trans = np.dot(homography_matrix, original_corners_3d)
        
        [x, y, c] = corners_3d_trans
        # To heterogeneous coordinates
        x = np.divide(x, c)
        y = np.divide(y, c)
        
        min_x = int(round(min(x)))
        min_y = int(round(min(y)))
        max_x = int(round(max(x)))
        max_y = int(round(max(y)))
        w_new = max_x
        h_new = max_y
        up_left_increased = [0, 0]
        
        if min_x < 0:
            w_new -= min_x
            up_left_increased[1] = abs(min_x) # How much we've extended the x-axis
        if min_y < 0:
            h_new -= min_y
            up_left_increased[0] = abs(min_y) # How much we've extended the y-axis
        
        # Increase frame for img1
        if w_new < img1.shape[1] + up_left_increased[1]:
            w_new = img1.shape[1] + up_left_increased[1]
        if h_new < img1.shape[0] + up_left_increased[0]:
            h_new = img1.shape[0] + up_left_increased[0]
        
        # Add increased length to transformed corner coordinates
        x = np.add(x, up_left_increased[1])
        y = np.add(y, up_left_increased[0])
        
        # Updating homography matrix
        original_corners = np.array([[0, 0],
                                    [w - 1, 0],
                                    [w - 1, h - 1],
                                    [0, h - 1]], dtype=np.float32)
        new_corners = np.array(np.array([x, y]).transpose(), dtype=np.float32)

        HomographyMatrix = cv2.getPerspectiveTransform(original_corners, new_corners)
        return [h_new, w_new], up_left_increased, HomographyMatrix


    def stitch_img(self, img1, mask1, img2, is_multiband_blending=False):
        """
        Stitch two images together

        Parameters
        ----------
        img1 : nd array
            nd array representation of image.
        mask1 : nd array
            Mask of img1, 255 for foreground, 0 for background.
        img2 : nd array
            nd array representation of image.
        is_multiband_blending : boolean, optional
            Whether to try multiband blending. 
            The default is False.

        Returns
        -------
        nd array
            Stitched result of img1 and img2.
        nd array
            Mask after stitching.

        """
        img2, mask_x, mask_y = self._project_to_cylinder(img2)
        mask2 = np.zeros(img2.shape, dtype=np.uint8)
        mask2[mask_y, mask_x] = 255
        
        kp1, kp2, good = self.find_good_matches(img1, img2)
        M, success = self.compute_homography_matrix(kp1, kp2, good)
        
        if not success:
            return None, mask1

        new_shape, up_left_increased, homograph_M = self.get_new_frame(img1, img2, M)
        img2_trans = cv2.warpPerspective(img2, homograph_M, (new_shape[1], new_shape[0]))
        mask2_trans = cv2.warpPerspective(mask2, homograph_M, (new_shape[1], new_shape[0]))
        
        
        img1_trans = np.zeros((new_shape[0], new_shape[1], 3))
        mask1_trans = np.zeros((new_shape[0], new_shape[1], 3), dtype=np.uint8)
        
        img1_trans[up_left_increased[0]:up_left_increased[0]+img1.shape[0], up_left_increased[1]:up_left_increased[1]+img1.shape[1]] = img1
        mask1_trans[up_left_increased[0]:up_left_increased[0]+img1.shape[0], up_left_increased[1]:up_left_increased[1]+img1.shape[1]] = mask1
        
        mask1_trans_masked = cv2.bitwise_and(cv2.bitwise_not(mask2_trans), mask1_trans)
        
        if is_multiband_blending:
            blender = MultibandBlender()
            if up_left_increased[1] != 0:
                stitched_img = blender.blend_images(img2_trans, img1_trans,
                                            mask2_trans, mask1_trans)
            else:
                stitched_img = blender.blend_images(img1_trans, img2_trans,
                                            mask1_trans, mask2_trans)
        else:
            img1_masked = cv2.bitwise_and(img1_trans.astype('uint8'), cv2.bitwise_not(mask2_trans))
            stitched_img = cv2.bitwise_or(img2_trans.astype('uint8'), img1_masked.astype('uint8'), mask1_trans_masked)

        mask_new = cv2.bitwise_or(mask1_trans, mask2_trans)
        return stitched_img, mask_new

    def stitch_imgs(self, imgs, is_multiband_blending=False):
        """
        Stitch a list of images.

        Parameters
        ----------
        imgs : list
            List of images in nd array representation.
        is_multiband_blending : boolean, optional
            Whether to apply Multi-band Blending when stitching.
            The default is False.

        Returns
        -------
        stitched_img : nd array
            Stitched result.

        """
        print(f"Stitching {len(imgs)} images...")

        stitched_img, mask_x, mask_y = self._project_to_cylinder(imgs[0])
        mask1 = np.zeros(stitched_img.shape)
        mask1[mask_y, mask_x] = 255
        for i in range(1, len(imgs)):
            img2 = imgs[i]
            print(f"Stitching {i+1}th image...")
            stitched_img, mask1 = self.stitch_img(stitched_img, mask1, img2, is_multiband_blending)
            if stitched_img is None:
                print("The stitching wasn't successful due to some errors! Exiting...")
                break
            stitched_img = cv2.normalize(stitched_img, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
            cv2.imwrite(f"out/middle/result{datetime.now():%Y_%m_%d}_{i+1}.png", cv2.resize(stitched_img, (960, 540)))
        
        stitched_img = cv2.resize(stitched_img, (960, 540)) # Resize to fit screen
        cv2.imshow("Final result", stitched_img)
        print("Your panorama is ready!")
        return stitched_img












