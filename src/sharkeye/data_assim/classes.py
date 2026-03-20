import hashlib
from PIL import Image
import cv2
import os
import subprocess
import glob
import shutil
import csv
from pathlib import Path
from icrawler.builtin import BingImageCrawler
from sharkeye.data_assim.config import Config
from sharkeye.data_assim.sharktrack_edited.app import main

class Dataset():
    def __init__(self, species_names: list = []):

        if not isinstance(species_names, list):
            species_names = [species_names]
        
        for species in species_names:
            if not isinstance(species, str):
                raise TypeError('species_names must be a list of strings')
        
        self.species_names = species_names


    def add_species(self, species_names: list ):
        # Try to cast to list if single path given
        if not isinstance(species_names, list):
            species_names = [species_names]
        
        for species in species_names:
            if not isinstance(species, str):
                raise TypeError('species_names must be a list of strings')
            
            if species in self.species_names:
                print(f'{species} is already in the dataframe, skipping this entry')

            else:
                self.species_names.append(species)
                self.make_file_structure(species)


    def make_file_structure(self, species_to_make:list = []):
        if species_to_make == []:
            species_to_make = self.species_names

        if species_to_make == []:
            raise ValueError('The .species_names attribute of the Dataset class is empty. Please populate' \
            'with an array of species names e.g ds.species_names = ["blacktip_reef", "grey_reef"] ')
        
        if not isinstance(species_to_make, list):
            species_to_make = [species_to_make]
        
        for species in species_to_make:
            for folder_name in ['uncropped', 'annotated', 'cropped']:
                try:
                    os.makedirs(Config.PROJECT_DIR / 'images' / folder_name / species)
                except FileExistsError:
                    print(f'Skipping images/{species}/{folder_name} because the folder already exists.')

            try:
                os.makedirs(Config.PROJECT_DIR / 'videos' / species)
            except FileExistsError:
                print(f'Skipping videos/{species} because the folder already exists.')

    
    def extract_frames_from_videos(self, video_path=None, save_folder=None):
        """
        Function that takes each frame from a video and copies it as a jpeg into the 
        corresponding species images folder.
        
        If video_path is a file path, the frames will be extracted from that video.
        If video_path is a folder path, the frames will be extracted from all videos in that folder.
        If video_path is empty, the frames will extracted from all videos in the video folder
        """

        if video_path is None:
            input_type = None
        
        else:
            video_path = Config.PROJECT_DIR / video_path
            if video_path.is_file():
                input_type = 'file'
            
            elif video_path.is_dir():
                input_type = 'folder'
            
            elif isinstance(video_path, list):
                input_type = 'list'

            else:
                raise ValueError(f'Please enter a valid file, directory, or None. Received {video_path}')

        if save_folder is None:
            save_type = None

        else:            
            save_folder = Config.PROJECT_DIR / save_folder

            if save_folder.is_dir():
                save_type = 'folder'

            else:
                raise ValueError(f'Please enter a valid directory, or None. Received {save_folder}')

        # If single file specified, insist on save_folder being given
        if input_type == 'file' and save_folder is None:
            raise ValueError('If specifying a single file, the save folder must' \
            'be specificed, e.g "images/uncropped/whitetip_reef"')

        # If single directory given, put in array to maintain typing
        if input_type == 'folder':
            video_path = [video_path]

        # If video_paths not given, set video_path from species names
        if video_path is None:
            video_path = [Config.PROJECT_DIR / 'videos' / species for species in self.species_names]

        # Case 1: single file
        if input_type == 'file':
            self._video_to_images(video_path, save_folder)


        # Case 2: folder
        elif isinstance(video_path, list):
            for i, path in enumerate(video_path):
                if save_folder is None:
                    save_path = Config.PROJECT_DIR / 'images' / 'uncropped' / path.name
                    if not os.path.exists(save_path):
                        raise ValueError('The save_path failed to be automatically generated. Try inputting' \
                        'the save_folder as an argument instead')

                files = os.listdir(path)
                if len(files) == 0:
                    print(f'No videos found in {path}')

                for file in files:
                    self._video_to_images(f'{path}/{file}', save_path)
        
        return
    



    def remove_duplicate_images(self, path_to_folders:list = []):
        """
        Removes duplicate images from a given folder of images. If folder_name = [],
        duplicates are removed from all .species_names in images/uncropped.
        """

        # Try to cast to list if single path given
        if not isinstance(path_to_folders, list):
            if os.path.isdir(path_to_folders):
                path_to_folders = [path_to_folders]
            else:
                raise TypeError('path_to_folders must be a folder path or a list of folder paths')
        

        # If path_to_folders not given, populate input paths automatically
        if path_to_folders == []:
            path_to_folders = [Config.PROJECT_DIR / 'videos' / species for species in self.species_names]

        # Case 1: list of folders is given
        elif path_to_folders != []:
            for folder in path_to_folders:
                if not os.path.isdir(folder):
                    input_path = Config.PROJECT_DIR / 'images' / 'uncropped' / folder
                    if not os.path.isdir(folder):
                        raise ValueError('The file path specified did not exist. A '
                                        'path was attempted to be made automatically '
                                        'but failed. Try inputting the full path. '
                                        f'Generated path: {input_path}')   
            
                self._remove_duplicates_from_folder(folder)
                print(f'Removed duplicates from {folder}')
                self.recount_image_names(folder)


        else:
            raise ValueError('path_to_folders must be folder path or a list of folder paths')

        return
    


    def get_annotated_images(self, path_to_folders:list = []):
        """
        Run folder of images through sharktrack. 
        
        If path_to_folders is not given, run all .species_names 
        folders in images/ through sharktrack. 

        If path_to_folders is given as just species names and not a complete file path, e.g 'whitetip_reef
        instead of 'images/uncropped/whitetip_reef', the function tries to create the path automatically
        
        Output saves to images/annotated/{species_name}
        """
        # Try to cast to list if single path given
        if not isinstance(path_to_folders, list):
            path_to_folders = [path_to_folders]

        # If path_to_folders empty, set to be all species in species.name    
        if path_to_folders == []:
            path_to_folders = [Path('images') / 'uncropped' / species for species in self.species_names]
  
        # Iterate through input_paths, generate save_paths, and pass to sharktrack
        for input_path in path_to_folders:
            input_path = Config.PROJECT_DIR / input_path
            if not input_path.is_dir():
                raise ValueError('The file path specified did not exist. A '
                                    'path was attempted to be made automatically '
                                    'but failed. Try inputting the full path. '
                                    f'Generated path: {input_path}')   
    
    
            save_folder = input_path.name
            save_path = Config.PROJECT_DIR / 'images' / 'annotated' / save_folder

            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            # If output folder already contains images and csv, delete these
            for f in glob.glob(f'{save_path}/*'):
                try: shutil.rmtree(f)
                except NotADirectoryError: os.remove(f)

            main(
                [
                    "--input", input_path,
                    "--output", save_path,
                    "--limit", "10000",
                    "--peek"
                ],
            standalone_mode=False
        )

        return


    
    def crop_images(self, path_to_folders:list = []):
        """
        Crops the images in the path_to_folders folders

        If no argument is passed, all images in images/.species_names are cropped
        """
        # Try to cast to list if single path given
        if not isinstance(path_to_folders, list):
            path_to_folders = [path_to_folders]

        # If path_to_folders empty, set to be all species in species.name    
        if path_to_folders == []:
            path_to_folders = [Path('images') / 'uncropped' / species for species in self.species_names]

        # Iterate through input_paths, generate save_paths and csv_paths, and pass to sharktrack
        for input_path in path_to_folders:
            input_path = Config.PROJECT_DIR / input_path
            if not input_path.is_dir():
                raise ValueError('The provided path was not a folder. A path was ' 
                                    'automatically generated, but this too was not found: '
                                    f'{input_path}. Check input_paths exist')   

            save_folder = input_path.name
            save_path = Config.PROJECT_DIR / 'images' / 'cropped' / save_folder

            csv_path = Config.PROJECT_DIR / 'images' / 'annotated' / save_folder / 'annotations.csv'
            if not csv_path.exists():
                print(f'no annotation file found for {save_folder}, skipping')
                break

            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            # If output folder already contains images and csv, delete these
            for f in glob.glob(f'{save_path}/*'):
                try: shutil.rmtree(f)
                except NotADirectoryError: os.remove(f)
            
            self._crop(input_path, save_path, csv_path)


    def scrape_images(self, query_terms, max_num=1000):
        for i, species in enumerate(self.species_names):
            bing = BingImageCrawler(storage={'root_dir': Config.PROJECT_DIR / 'images' / 'uncropped' / species})

            bing.crawl(keyword=f'{query_terms[i]} shark', 
                file_idx_offset='auto',
                max_num=max_num)

            bing.crawl(keyword=f'{query_terms[i]}+shark', 
                file_idx_offset='auto',
                max_num=max_num)

            bing.crawl(keyword=f'{query_terms[i]} shark swimming', 
                file_idx_offset='auto',
                max_num=max_num)


            bing.crawl(keyword=f'{query_terms[i]}+shark+swimming', 
                file_idx_offset='auto',
                max_num=max_num)


        self._change_image_names()
        return

    
    def _change_image_names(self):
        for species in self.species_names:
            folderpath = Config.PROJECT_DIR / 'images' / 'uncropped' / species

            fnames = os.listdir(folderpath)
            updated_fnames = [name.lstrip('0') if name != '0.jpg' else name for name in fnames]

            for i in range(len(fnames)):
                os.rename(f'{folderpath}/{fnames[i]}', f'{folderpath}/{updated_fnames[i]}')

        return


    @staticmethod
    def _crop(images_to_crop, save_path, csv_path, confidence_cutoff=0):

        with open(csv_path, "r") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader, None)
            for i, line in enumerate(reader):
                data_row = line[0].split(',')
                fname, xmin, ymin, xmax, ymax, confidence = data_row[:6]
                if fname != '0.jpg':
                    fname = fname.lstrip('0')
                if float(confidence) > float(confidence_cutoff):
                    img = Image.open(f'{images_to_crop}/{fname}')
                    cropped = img.crop((int(xmin), int(ymin), int(xmax), int(ymax)))
                    cropped.save(f'{save_path}/{fname}')
                    print('saved cropped image number', i)
                
        return      
    

    def delete_dataset(self):
        input_ = None
        while input_ not in ['y', 'n', 'q']:
            input_ = input('Are you sure you want to delete this dataset? (y/n) \n')

        if input_ == 'y':
            shutil.rmtree('images')
            shutil.rmtree('videos')
        elif input_ == 'n':
            print('Database deletion cancelled')
        else:
            return

    @staticmethod
    def _remove_duplicates_from_folder(directory_path):
        hashes = set()

        for filename in os.listdir(directory_path):
            path = os.path.join(directory_path, filename)
            digest = hashlib.sha1(open(path,'rb').read()).digest()
            if digest not in hashes:
                hashes.add(digest)
            else:
                os.remove(path)
                print(f'removed image: {filename}')








    # Function for extracting jpegs from mp4s
    @staticmethod
    def _video_to_images(path_to_video, save_folder):

        vidcap = cv2.VideoCapture(path_to_video)
        success,image = vidcap.read()
        filenames = os.listdir(save_folder)
        if filenames == []:
            count = 0
        else:
            filenames = [int(name.split('.')[0]) for name in filenames]
            count = max(filenames) + 1

        while success:
            cv2.imwrite(f"{save_folder}/{count}.jpg", image)     # save frame as JPEG file      
            success,image = vidcap.read()
            print(f'{path_to_video} - read a new frame: ', success)

            count += 1

        return




    @staticmethod
    def recount_image_names(path_to_folders: list):
        if not isinstance(path_to_folders, list):
            if os.path.isdir(path_to_folders):
                path_to_folders = [path_to_folders]
            else:
                raise TypeError('path_to_folders must be a folder path or a list of folder paths')
        

        for folder in path_to_folders:
            fnames = os.listdir(folder)
            fnames_nums = [int(name.split('.')[0]) for name in fnames]
            fnames_nums.sort()
            fnames = [f'{name}.jpg' for name in fnames_nums]
            updated_fnames = [f'{count}.jpg' for count in range(len(fnames))]
    
            for i in range(len(fnames)):
                os.rename(f'{folder}/{fnames[i]}', f'{folder}/{updated_fnames[i]}')

        return
    

    # @staticmethod
    # def change_image_names(path_to_folder):

    #     for folder in path_to_folder:
    #         fnames = os.listdir(folder)
    #         updated_fnames = [name.lstrip('0') for name in fnames if name != '0.jpg']

    #         for i in range(len(fnames)):
    #             os.rename(f'{folder}/{fnames[i]}', f'{folder}/{updated_fnames[i]}')

    #     return



        


