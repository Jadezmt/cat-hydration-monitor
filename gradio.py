import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from prediction import inference
import tempfile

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
    plt.subplots_adjust(left=0.2, bottom =0.2, right=0.8, top=0.8)
    
    
    # Save the chart as a temporary file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:
        plt.savefig(temp.name)
        return temp.name  # Return the file path



# Define date input interfaces
start_date = gr.inputs.Date(label="Start Date")
end_date = gr.inputs.Date(label="End Date")

#design output(image framework)
gr.Markdown("""
**Water, however, is as vital to a cat\'s survival as it is to that of humans. 60-70% of their body weight is water. Despite being good for them, many cats don’t like drinking water, especially if it’s still or standing water. This dislike for water can lead to a dehydrated cat, so it’s important to monitor your cat’s water intake. Cats need varying amounts of water based on their weight and the type of food they eat (dry kibble or canned wet food). A cat should drink on average 60mls/kg per day of water.
""")

plot_img = gr.outputs.Image(plot=True)

# Create Gradio Interface
iface = gr.Interface(fn=get_predictions, inputs=[start_date, end_date], outputs=plot_img, title="Cat Drinking Water", )


iface.launch()


