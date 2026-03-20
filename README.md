# sharkeye
Repo for classification of sharks species for Intelligent Earth Deep Learning Lab - By Greg Munday and Sam Barnett

## Getting setup
Start a virtual environment frmo the project's route directory. Activate it and run `pip install -e .` from the terminal. Install all dependencies in requirements.txt.

Open `src/sharkeye/config.py` and set  `PROJECT_DIR` to your project's route directory. You can get this by typing `pwd` in the terminal. After this you should be good to go.

## Data assimilation
- The notebook `example_usage.ipynb` in the scripts folder shows how to create a database of images from videos and trawling the web.

- There are two methods for the data assimilation: creating a new database from scratch, and adding an new species to an existing database. The notebook details both of these methods.

## Note for Greg
- Cropped images you probably want to pull fromfor training are in the root directory `images/cropped/` folder. They are sorted into folders by species. 