import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from prediction import inference

#Load the data
df = pd.read_csv('prediction.csv')

#convert 'date' column to datetime
df['date'] = pd.to_datetime(df['date'])

def get_predictions(start_date, end_date):
    # Filter dataframe based on dates
    now = datetime.now()
    mask = (df['date'] == now.date()) 
    filtered_df = df.loc[mask]
    
    filtered_cls = filtered_df[filtered_df('predicted_class') == 1]
    drinking_freq = df.groupby([df['time'].dt.hour]).count()

    

    # Plot the data
    x_list = [str(i+1) for i in range(24)]
    plt.figure(figsize=(12, 6))
    plt.plot(x_list, drinking_freq, marker='o')
    plt.xlabel('hour')
    plt.ylabel('drinking frequency')
    plt.title('Number of Drinking times Over Time')
    plt.grid(True)
    plt.show()


# Define date input interfaces
start_date = gr.inputs.Date(label="Start Date")
end_date = gr.inputs.Date(label="End Date")


# Create Gradio Interface
iface = gr.Interface(fn=get_predictions, inputs=[start_date, end_date], outputs="plot")


iface.launch()


