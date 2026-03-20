from sharkeye.data_assim.classes import Dataset

ds = Dataset(["whitetip_reef", "grey_reef"])
ds.make_file_structure()

ds.scrape_images(['whitetip reef', 'grey reef'])


# ds.extract_frames_from_videos()

# ds.remove_duplicate_images() 

# ds.get_annotated_images()

# # Note path here should be to uncropped images, not annotated images!
# ds.crop_images()

# ds.add_species(['whitetip_reef', 'nurse'])

# print(ds.species_names)

 


### TODO: add ability to just input species names for files.
# ds.extract_frames_from_videos('videos/whitetip_reef')

# ds.remove_duplicate_images('images/uncropped/whitetip_reef')

# ds.get_annotated_images('images/uncropped/whitetip_reef')
# ds.crop_images('images/uncropped/whitetip_reef')
# ds.delete_dataset()



