import hashlib
from PIL import Image
import cv2
import os
import subprocess
import glob
import shutil
import csv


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
                    os.makedirs(f'images/{folder_name}/{species}')
                except FileExistsError:
                    print(f'Skipping images/{species}/{folder_name} because the folder already exists.')

            try:
                os.makedirs(f'videos/{species}')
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

        # Check input is correct type
        if not isinstance(video_path, str) and video_path is not None:
            raise TypeError('Video path must be a string or empty')
        

        # If single file specified, insist on save_folder being given
        if os.path.isfile(video_path) and save_folder is None:
            raise ValueError('If specifying a single file, the save folder must' \
            'be specificed, e.g "images/uncropped/whitetip_reef"')
        
        # If single file specified, make sure save_folder exists
        if os.path.isfile(video_path) and not os.path.exists(save_folder):
            raise ValueError('The specified video_path or save_path does not exist')
        


        # Case 1: single file
        if os.path.isfile(video_path):
            self._video_to_images(video_path, save_folder)


        # Case 2: folder
        elif os.path.isdir(video_path):
            if save_folder is None:
                save_folder = video_path.split('/')[-1]
                save_path = f'images/uncropped/{save_folder}'

                if not os.path.exists(save_path):
                    raise ValueError('The save_path failed to be automatically generated. Try inputting' \
                    'the save_folder as an argument instead')

            files = os.listdir(video_path)

            for file in files:
                self._video_to_images(f'{video_path}/{file}', save_path)



        # Case 3: where all species' videos are to be extracted
        elif video_path is None:
            folders = os.listdir('videos/')
            save_folders = [f'images/uncropped/{folder}' for folder in folders]
            print('save folders', save_folders)

            if folders != self.species_names:
                raise ValueError('An species has been added or removed from /videos that does' \
                'not have a corresponding folder in the images/. Create a corresponding ' \
                'folder in /images or remove the species from /videos')
            
            else:
                # Get paths to each species folder
                paths_to_folders = [f'videos/{folder}' for folder in folders]

                # Get path to each file in each species folder
                for i, path in enumerate(paths_to_folders):
                    files = os.listdir(path)

                    # Extract frames from each file
                    for file in files:
                        self._video_to_images(f'{path}/{file}', save_folders[i])
                    

        else:
            raise ValueError('video_path not recognised')
        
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
        

        # Case 1: list of folders is given
        if path_to_folders != []:
            for folder in path_to_folders:
                if os.path.isdir(folder):
                    raise ValueError(f'No folder found for path {folder}')
                self._remove_duplicates_from_folder(folder)
                print(f'Removed duplicates from {folder}')
                self.recount_image_names(folder)

        # Case 2: path_to_folders not given
        elif path_to_folders == []:
            for species in self.species_names:
                folder = f'images/uncropped/{species}'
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
            path_to_folders = [f'images/uncropped/{species}' for species in self.species_names]


        # Iterate through input_paths, generate save_paths, and pass to sharktrack
        for input_path in path_to_folders:
            if not os.path.isdir(input_path):
                input_path = f'images/uncropped/{input_path}'
                if not os.path.isdir(input_path):
                    raise ValueError('The file path specified did not exist. A '
                                      'path was attempted to be made automatically '
                                       'but failed. Try inputting the full path. '
                                       f'Generated path: {input_path}')   
        
    
            save_folder = input_path.split('/')[-1]
            save_path = f'images/annotated/{save_folder}'

            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            # If output folder already contains images and csv, delete these
            for f in glob.glob(f'{save_path}/*'):
                try: shutil.rmtree(f)
                except NotADirectoryError: os.remove(f)
            
            subprocess.run(["src/generate_bounding_boxes.sh", input_path, save_path])
            
        return
    

    
    def crop_images(self, path_to_folders:list = []):
        # Try to cast to list if single path given
        if not isinstance(path_to_folders, list):
            if os.path.isdir(path_to_folders):
                path_to_folders = [path_to_folders]
            else:
                raise TypeError('path_to_folders must be a folder path or a list of folder paths')
            
        # If path_to_folders empty, set to be all species in species.name    
        if path_to_folders == []:
            path_to_folders = [f'images/uncropped/{species}' for species in self.species_names]
            

        # Iterate through input_paths, generate save_paths and csv_paths, and pass to sharktrack
        for input_path in path_to_folders:
            if not os.path.isdir(input_path):
                raise ValueError(f'No folder found for path {input_path}')   
    
            save_folder = input_path.split('/')[-1]
            save_path = f'images/cropped/{save_folder}'

            csv_path = f'images/annotated/{save_folder}/annotations.csv'

            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            # If output folder already contains images and csv, delete these
            for f in glob.glob(f'{save_path}/*'):
                try: shutil.rmtree(f)
                except NotADirectoryError: os.remove(f)
            
            self._crop(input_path, save_path, csv_path)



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
                    print(fname)
                    img = Image.open(f'{images_to_crop}/{fname}')
                    cropped = img.crop((int(xmin), int(ymin), int(xmax), int(ymax)))
                    cropped.save(f'{save_path}/{fname}')
                    print('saved cropped image number', i)
                
        return      
    
    def delete_dataset(self):
        shutil.rmtree('images')
        shutil.rmtree('videos')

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



        


