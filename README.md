This repository if for merging Net Migration data with other variables:

****Datasets:****

  Net Migration: raster_netMgr_2000_2019_annual.tif
  
  Precipitation: cru_ts4.09.1901.2024.pre.dat.nc
  
  Temperature: cru_ts4.09.1901.2024.tmp.dat.nc
  
  GDP: GDP_025d (2000-2100)

****Spatial Resampling and Allignment****

**1-extract_raster.py**: This is used to extract (expected range 1990-2019, 30 years) and aggregate rasters from monthly to annual. 

Input netCDF files of monthly temperature and precipitation (1901-2024, 1488 bands)

  Precipitation: Aggregated by Sum
  
  Temeprature: Aggretaed by Mean
  
This is done in ArcGIS pro by bilinear resampling to 4320 by 2160 as Net Migration data and snap to raster to allign lower-left corner.
<img width="1881" height="915" alt="image" src="https://github.com/user-attachments/assets/6e5e72aa-4ef5-47d8-b232-27f1b05339f6" />



****Merging data****

**2-data_merge.py**: This is used to merge the pre-processed data. Input preprocessed variables (e.g., tmp, pre, and gdp) and Net Migration (2000-2019) and output a csv file 

Lag Calculation: For year Y and lag n of a lag variable, the output will be mean((Y-1),(Y-2),...,(Y-n-1)).

  For example, for NetMigration in 2000, if we want a 3 year lag temperature (T), the output will be mean(T1999, T1998, T1997)
<img width="1876" height="894" alt="image" src="https://github.com/user-attachments/assets/a0ace6d8-809e-4fb8-b11c-abe14862d97c" />

****Output Demonstration****

The output file is in csv format with lat and lon (3 digits), year (integer), others (1 digit)

<img width="945" height="571" alt="image" src="https://github.com/user-attachments/assets/a96199b2-6cc4-4418-8b46-659a7e3d67b3" />



