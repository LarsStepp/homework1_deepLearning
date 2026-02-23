

# Homework 1 Lars Stepputat

## MLP 
First, an MLP was designed that was trained on the positions arising from an action and an initial image.

### Errors and Losses
Test MSE Loss: 0.063487
Mean L2 Error: 0.348082
Median L2 Error: 0.346568

![](MLP_losses.png "MLP model's losses over epochs")
![](MLP_test_error_hist.png "Error Histogram")


## CNN (position)
In this part of the homework, a CNN architecture was trained on the positions arising from an action and an initial image. 

### Errors and Losses
Testerror:
Test MSE Loss: 0.004803
Mean L2 Error: 0.091206
Median L2 Error: 0.082236


![](CNN_no_prediction_losses.png "CNN model's Losses over epochs")
![](CNN_no_prediction_test_error_hist.png "Error Histogram")

## CNN (image)
Now instead, the CNN was trained on the actual images after an action was performed. In this way, the CNN can be used to generate images based on an initial image and an assigned action.

### Errors and Losses
Test MSE Loss: 0.001003
Mean L2 Error: 6.935133
Median L2 Error: 7.080236

![](CNN_prediction_losses.png "CNN model's Losses over epochs")

### Generated image
The CNN was then used to generate a predicted image based on a initial position and an action. In the figure below, the initial position, the actual new position and the predicted new position are shown.

![](CNN_prediction_comparison.png "generated image of CNN compared to real image")



