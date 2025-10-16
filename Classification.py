import pandas as pd
telescope_csv = 'Z:/Downloads/College/Term 7/Machine Learning Practicing/Assignment1/telescope_data/telescope_data.csv' 

df = pd.read_csv(telescope_csv)

# Display the first few rows of the DataFrame to verify
# print(df.head()) 

# print(df.info())

no_g= df['class'].value_counts()['g']
no_h= df['class'].value_counts()['h']
print(no_g)
print(no_h)
difference = abs(no_g - no_h)
total_entries = no_g + no_h

print(f"Amount needed to be removed is: {difference}")
# There the amount of reading that we need to remove is no_g - no_h from the g class

# Drop random readings from the g class

condition = df['class'] == 'g'
new_df= df[condition].sample(n=(total_entries- difference), random_state=42)

print(new_df['class'].value_counts())
