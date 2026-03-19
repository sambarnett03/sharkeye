from classes import Dataset

ds = Dataset(["blacktip_reef", "grey_reef"])
# ds.make_file_structure()

# ds.extract_frames_from_videos()

# ds.remove_duplicate_images() 

ds.get_annotated_images(2)

# Note path here should be to uncropped images, not annotated images!
# ds.crop_images()

# ds.add_species(['whitetip_reef', 'nurse'])

# print(ds.species_names)

 


### TODO: add ability to just input species names for files.