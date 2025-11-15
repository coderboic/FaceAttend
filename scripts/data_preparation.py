import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import pickle
import json

class DataPreparation:
  """
  Handles loading, organizing, and preparing face recognition dataset.

    Key responsibilities:
    - Scan archive folders (train/val)
    - Create person ID labels
    - Load image metadata
    - Handle data organization
    """
  def __init__(self,archive_path):
    self.archive_path=archive_path
    self.train_path=os.path.join(archive_path,'train')
    self.val_path=os.path.join(archive_path,'val')
    self.person_label_map={}
    self.reverse_label_map={}
    self.data=[]
    self.df=None

  def create_person_labels(self):
    """
    Create labels for all unique persons in both train and val folders.
    This ensures we capture everyone, even if they only appear in one folder.
    """
    print("creating person labels")

    # Collect all unique person folders from BOTH train and val directories
    all_person_folders = set()
    
    # Get person folders from train directory
    if os.path.exists(self.train_path):
      train_folders = [f for f in os.listdir(self.train_path) 
                       if os.path.isdir(os.path.join(self.train_path, f))]
      all_person_folders.update(train_folders)
    
    # Get person folders from val directory
    if os.path.exists(self.val_path):
      val_folders = [f for f in os.listdir(self.val_path) 
                     if os.path.isdir(os.path.join(self.val_path, f))]
      all_person_folders.update(val_folders)
    
    # Sort to ensure consistent labeling
    sorted_persons = sorted(all_person_folders)
    
    # Create label mappings
    for idx, person_folder in enumerate(sorted_persons):
      self.person_label_map[person_folder] = idx
      self.reverse_label_map[idx] = person_folder

    print(f"Created labels for {len(self.person_label_map)} unique persons")
    return self.person_label_map

  def load_images_from_folder(self,folder_path,dataset_type):
    """
    Load all valid images from a folder.

        This function:
        1. Lists all files in a folder
        2. Filters for image files only (jpg, png, etc.)
        3. Creates list of image paths with metadata

        Args:
            folder_path (str): Path to folder containing images
                              Example: /archive/train/n000002
            dataset_type (str): Either 'train' or 'val'
                               We tag each image with this label
    """
    images=[];

    person_folder=os.path.basename(folder_path)
    valid_extensions={'.jpg','.jpeg','.png','.bmp','.tiff'}

    if not os.path.exists(folder_path):
      return images

    for filename in os.listdir(folder_path):
      file_ext=os.path.splitext(filename)[1].lower()

      if file_ext in valid_extensions:
        image_path=os.path.join(folder_path,filename)

        if os.path.isfile(image_path):
          images.append((image_path,person_folder,dataset_type))

    return images

  def load_all_images(self):

    print("Loading image paths from train and val folders...")

    all_persons=set(self.person_label_map.keys())

    for person_folder in all_persons:

      train_person_path=os.path.join(self.train_path,person_folder)

      # Get list of training images for this person
      # Call load_images_from_folder() with 'train' label
      # Returns: [('/path/img1.jpg', 'n000002', 'train'), ...]
      train_images=self.load_images_from_folder(train_person_path,'train')


      val_person_path=os.path.join(self.val_path,person_folder)

      val_images=self.load_images_from_folder(val_person_path,'val')

      # combine training and validation images
      all_person_images=train_images+val_images

      person_id=self.person_label_map[person_folder]

      for image_path,person_name,dataset_type in all_person_images:
        self.data.append({
          'image_path':image_path,
          'person_id':person_id,
          'person_name':person_name,
          'dataset_type':dataset_type,
          'filename':os.path.basename(image_path) # just the filename
        })
    print(f"Loaded {len(self.data)} total images")

    return self.data

  def examine_image_properties(self):

    print("Examining image properties (may take A minute)")

    heights=[] # Height of each image in pixels
    widths=[] # width of each image in pixels
    channels_list=[] # no. of channels RGB - 3 grayscale -1
    file_sizes=[] # in kb
    problematic_images=[]

    # Loop through all image records we loaded earlier
    # enumerate() gives us index (0, 1, 2, ...) and record (the dictionary)
    for idx,record in enumerate(self.data):

      if idx% 1000 == 0:
        print(f"processing image {idx}/{len(self.data)}")
      # Get the image path from the record dictionary
      # record['image_path'] accesses value with key 'image_path'
      image_path=record['image_path']

      try:
        image=cv2.imread(image_path)

        if image is None:
          problematic_images.append({
            'path':image_path,
            'issue':'cannot read the image'
          })
          #skip to next image
          continue
        # shape returns tuple:(height,width,channels)
        height,width,channels=image.shape

        # Get file size in KB
        # os.path.getsize() return size in bytes
        file_size_kb=os.path.getsize(image_path)/1024

        heights.append(height)
        widths.append(width)
        channels_list.append(channels)
        file_sizes.append(file_size_kb)

        record['height']=height
        record['width']=width
        record['channels']=channels
        record['file_size_kb']=file_size_kb

        if channels == 1:
          problematic_images.append({
            'path':image_path,
            'issue':'Grayscale image(not RGB)'
          })

        if height < 50 or width < 50:
          problematic_images.append({
              'path': image_path,
              'issue': 'Image very small (< 50x50)'
          })
      except Exception as e:
        problematic_images.append({
          'path':image_path,
          'issue':f'Error reading : {str(e)}'
        })
        #str(e) converts error objects to text string

    #Print Statistics
    #Now print the stats about all images we processed
    print(f"\n image Dimensions")
    #np.min() finds min value in array
    print(f" Height- Min{np.min(heights)},MAX:{np.max(heights)},Mean:{np.mean(heights):.1f}")
    print(f"  Width  - Min: {np.min(widths)}, Max: {np.max(widths)}, Mean: {np.mean(widths):.1f}")
    
    # Get unique channel counts
    unique_channels = set(channels_list)
    for ch in sorted(unique_channels):
      # Count how many images have this number of channels
      # channels_list.count(ch) counts occurrences of value ch
      count = channels_list.count(ch)
      # Create descriptive name for channel count
      # If 3 channels = RGB, otherwise = Grayscale
      ch_name = f"{ch} channels (RGB)" if ch == 3 else f"{ch} channels (Grayscale)"
      print(f"  {ch_name}: {count} images")

    #print file size attributes
    print(f"\n File Sizes:")
    print(f"  Min: {np.min(file_sizes):.1f} KB")
    print(f"  Max: {np.max(file_sizes):.1f} KB")
    print(f"  Mean: {np.mean(file_sizes):.1f} KB")
    print(f"\nProblematic Images: {len(problematic_images)}")
    return problematic_images

  def create_dataframe(self):
    """ Create Pandas DataFrame from loaded data"""
    print("Creating pandas DataFrame from loaded data ...")
    self.df=pd.DataFrame(self.data)
    columns_order=['image_path','filename','person_id','person_name','dataset_type','height','width','channels','file_size_kb']
    # Get only columns that actually exist in our DataFrame
    # Not all records might have all columns (some might be missing properties)
    # [col for col in columns_order if col in self.df.columns]
    # This is a "list comprehension" - creates new list with only valid columns
    available_columns = [col for col in columns_order if col in self.df.columns]

    # Reorder columns in DataFrame
    # self.df[column_list] selects only those columns in that order
    self.df = self.df[available_columns]
    print(f"DataFrame shape : {self.df.shape}")
    return self.df

  def save_dataframe(self,output_path):
    self.df.to_csv(output_path,index=False)
    print(f"Saved DataFrame to {output_path}")

  def save_label_mappings(self,output_path):
    """
    Save person label mappings to pickle file.

    Args:
        output_path (str): Path to save the JSON file
    """
    print(f"Saving label mappings ");
    label_map_path=os.path.join(output_path,'person_label_map.pkl')
    #open file in write-binary mode('wb')
    #'w'=write , 'b'=binary
    # with handels errors and closes file automatically
    with open(label_map_path,'wb') as f:
      #pickle.dump(object,file) saves object to file
      pickle.dump(self.person_label_map,f)
    print(f"Saved person label map to {label_map_path}")

    reverse_map_path=os.path.join(output_path,'reverse_label_map.pkl')

    with open(reverse_map_path,'wb') as f:
      pickle.dump(self.reverse_label_map,f)
    print(f"Saved reverse label map to {reverse_map_path}")

  # split into sets method
  def split_dataset(self,test_ratio=0.2,random_seed=42):
    # Further split training data into train ,test and validation sets
    # validation set can be used for hyperparameter tuning and checking the model performance during training
    # Args : Fraction of validation data to use as test set 0.2 = 20% of value becomes test set
    print(f"Splitting data into train/val/test sets ..")
    val_data=self.df[self.df['dataset_type'] == 'val']
     # Calculate split point
    # int() converts float to integer (truncates decimal)
    # Example: len(val_data) = 1000, test_size = 0.1
    #          split_idx = int(1000 * (1 - 0.1)) = int(900) = 900
    # This means first 900 stay as val, last 100 become test
    split_idx=int(len(val_data)*(1-test_ratio))
    # Get indices (row positions) for validation set
    # val_data.index gives all row numbers in val_data
    # [:split_idx] means "get from start up to split_idx"
    val_indices = val_data.index[:split_idx]
    # Get indices for test set
    # [split_idx:] means "get from split_idx to end"
    test_indices = val_data.index[split_idx:]
    #create dictionary with all three splitsd
    splits={
      'train':self.df[self.df['dataset_type']=='train'],
      'val':self.df.loc[val_indices],
      'test':self.df.loc[test_indices]
    }
    print(f" Train: {len(splits['train'])} images")
    print(f"val: {len(splits['val'])} images")
    print(f"test: {len(splits['test'])} images")
    return splits

  # Run full pipline method

  def run_full_pipeline(self,output_dir):
    print("\n" + "="*60)
    print("starting data preparation pipeline")
    print("="*60 + "\n")
    self.create_person_labels()

    self.load_all_images()

    problematic_images=self.examine_image_properties()

    self.create_dataframe()

    splits=self.split_dataset(test_ratio=0.2,random_seed=42)
    # Ensure output directory exists
    os.makedirs(output_dir,exist_ok=True)
    # Save metadata DataFrame for each split
    self.save_dataframe(os.path.join(output_dir,'metadata.csv'))
    self.save_label_mappings(output_dir)

    print("\n"+"="*60)
    print("Data preparation pipeline completed")
    print("="*60+"\n")
    return {
      'dataframe':self.df,
      'splits':splits,
      'problematic_images':problematic_images,
      'person_label_map':self.person_label_map
    }

if __name__ == "__main__":
    """
    Main execution block.

    __name__ is a special Python variable that equals:
    - "__main__" if script is run directly (python 01_data_preparation.py)
    - The module name if script is imported from another file

    So this code runs ONLY when script is executed directly, not when imported.
    """

    # Set path to archive folder (where all images are)
    # This is where your train/ and val/ folders are located
    archive_path = "/home/rishabh/Desktop/projects/attendance_system_Self/archive"

    # Set path to output directory (where to save results)
    output_dir = "/home/rishabh/Desktop/projects/attendance_system_Self/data"

    # Create a DataPreparation object
    # This calls __init__() method automatically
    prep = DataPreparation(archive_path)

    # Run the complete pipeline
    # This calls run_full_pipeline() which orchestrates all steps
    results = prep.run_full_pipeline(output_dir)

    # Print final summary
    print("\nSUMMARY:")
    # len() returns number of items
    print(f"  Total images: {len(results['dataframe'])}")
    print(f"  Total unique persons: {len(results['person_label_map'])}")
    print(f"  Problematic images found: {len(results['problematic_images'])}")
