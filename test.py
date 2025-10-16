import pandas as pd
import numpy as np

# Create a sample DataFrame
data = {'col1': [1, 2, 3], 'col2': [4, 5, 6]}
df = pd.DataFrame(data)

print("Original DataFrame:")
print(df)

# Get the underlying NumPy array
array_values = df.values
print("\nNumPy array from df.values:")
print(array_values)
print(f"Shape of array_values: {array_values.shape}")

# Reshape the array
reshaped_array = array_values.reshape(3, 2) # Reshape to 3 rows, 2 columns (same as original)
print("\nReshaped array (3x2):")
print(reshaped_array)

# Reshape to a 1D array
one_d_array = array_values.reshape(-1) # -1 automatically calculates the dimension
print("\nReshaped to 1D array:")
print(one_d_array)
print(f"Shape of one_d_array: {one_d_array.shape}")

# Reshape to a different 2D shape (if compatible with total number of elements)
# For example, if we had 6 elements, we could reshape to (2, 3)
# reshaped_to_2x3 = array_values.reshape(2, 3) # This would raise an error with current data