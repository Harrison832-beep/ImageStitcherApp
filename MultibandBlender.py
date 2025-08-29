import numpy as np
import cv2
from utils import show

class MultibandBlender:

    def _get_gaussian_pyramid(self, img, num_level):
        global img_list
        """

        Parameters
        ----------
        level : int
            Number of pyramid levels.
            Level 1 means there is only the original image in the pyramid

        Returns
        -------
        List of down-sampled images
        """
        img_list = [img]
        for i in range(num_level-1):
            img_list.append(cv2.pyrDown(img_list[i]))
        return img_list


    def _get_laplacian_pyramid(self, img, num_level):
        """

        Parameters
        ----------
        img : TYPE
            DESCRIPTION.
        level : TYPE
            DESCRIPTION.

        Returns
        -------
        A list of Laplacian images

        """
        
        gaussian_pyramid = self._get_gaussian_pyramid(img, num_level)
        laplacian_pyramid = [gaussian_pyramid[num_level-1]]
        for i in range(num_level-1, 0, -1):
            high_level_img = gaussian_pyramid[i] # Image at higher level in the pyramid
            low_level_img = gaussian_pyramid[i-1]
            #show("high level", high_level_img)
            #show("low level", low_level_img)
            low_w = low_level_img.shape[1]
            low_h = low_level_img.shape[0]
            
            laplacian_img = cv2.subtract(low_level_img, cv2.pyrUp(high_level_img, dstsize=(low_w, low_h)))
            laplacian_pyramid.append(laplacian_img)
        laplacian_pyramid.reverse()
        return laplacian_pyramid


    def _blend_laplacian_pyramid(self, LA, LB, mask_pyramid):
        LS = []
        for i in range(len(mask_pyramid)):
            
            mask = mask_pyramid[i]
            # print(i, mask.shape, LA[i].shape, LB[i].shape)
            LS.append(LA[i]*mask + LB[i]*(1-mask))
        
        return LS


    def _reconstruct_image(self, LS):
        recovered_image = LS[-1]
        for laplacian in LS[-2::-1]:
            h, w = laplacian.shape[:2]
            # print(recovered_image.shape, laplacian.shape)
            recovered_image = cv2.pyrUp(recovered_image, dstsize=(w, h))
            recovered_image = cv2.add(recovered_image, laplacian)
        return recovered_image


    def blend_images(self, img1, img2, mask1, mask2):
        global mask_blend, mask_length, mask_overlap, mask_overlap_length, \
            mask_overlap_blend, overlap_start, overlap_end
        # Multi-band Blending
        max_num_level = int(np.floor(np.log2(min(img1.shape[0], img1.shape[1],
                                                img2.shape[0], img2.shape[1]))))
        
        
        mask_overlap = cv2.bitwise_and(mask1, mask2)
        # show('mask overlap', mask_overlap)
        mask_blend = np.zeros(img1.shape)
        mask_overlap_blend = np.zeros(img1.shape)
        
        
        # show("mask overlap - before", mask_overlap)
        overlap_start = overlap_end = 0
        for i in range(mask_overlap.shape[1]):
            if np.any(mask_overlap[:, i]):
                overlap_start = i
                break
        
        for i in range(mask_overlap.shape[1]):
            if np.any(mask_overlap[:, i]):
                overlap_end = i
        '''
        mask_overlap[:, :overlap_start + (overlap_end-overlap_start)//2] = 0
        show("mask overlap - after", mask_overlap)
        
        mask_blend = cv2.bitwise_and(cv2.bitwise_not(mask_overlap), mask1)
        mask_blend = np.where(mask_blend>0, 1, 0).astype('uint8')
        '''
        for i in range(mask1.shape[2]):
            channel = mask1[:, :, i]
            mask_blend[:, :, i] = np.where(np.any(channel, axis=0), 1, 0)
        
        # show('blend mask - before', mask_blend)
        
        for i in range(mask_overlap.shape[2]):
            channel = mask_overlap[:, :, i]
            mask_overlap_blend[:, :, i] = np.where(np.any(channel, axis=0), 1, 0)
        
        mask_length = mask_blend[0, :, 0].sum().astype('int')
        mask_overlap_length = mask_overlap_blend[0, :, 0].sum().astype('int')
        
        mask_blend[:, mask_length-mask_overlap_length//2:] = 0
        
        # show("Blender - img1", img1)
        # show("Blender - img2", img2)
        # show("blend mask - after", mask_blend)
        # '''
        mask_pyramid = self._get_gaussian_pyramid(mask_blend, max_num_level)
        LA = self._get_laplacian_pyramid(img1, max_num_level)
        LB = self._get_laplacian_pyramid(img2, max_num_level)
        LS = self._blend_laplacian_pyramid(LA, LB, mask_pyramid)
        
        img = self._reconstruct_image(LS)
        img[img>255] = 255
        img[img<0] = 0
        return img
