

Hey Guys, 

I wanted to roadmap the Machine Learning (ML) Pipeline so it's really clear how ML works and the steps we need to undertake.
It goes something like this:

     1. Data pre-processed and split into test set and training set
     2. Choosing the correct algorithm for our needs. (stefano said he would show us in lecture 5)
     3. Training the model on training set
     4. Evaluate and tune model
     5. Success and Report!

1.   **Processing the Data for the Model** 
        - Need to remove NaN values (techniques: imputation, deletion or even model values)
        - Be grounded in physics, do all of these parameters affect conductivity? Pick most important properties.
        - Feature Scaling - Essentially some alogrithms rely on distances between numbers for weighting, so if values have 
                            different ranges i.e. Annual income vs bodyweight, the algorithm will bias towards the bigger number.

2. **Choosing the correct algorithm for our needs**
    - Here is a good website/article I found that sums some algorithms up [neatly.](https://www.sas.com/en_gb/insights/articles/analytics/machine-learning-algorithms.html#:~:text=Choosing%20the%20right%20machine%20learning,data%20points%20and%20much%20more)
    - We need to take a good look at our cleaned data and decide the pros and cons for each (I'm researching that currently)
    - It must be a classifer and he is only teaching us supervised learning algorithms which narrows it down.

4. **Training the model on training set** *(3 step process)*
     - Infer/predicts conductivity
     -  Loss/error functions rewards/punishes it depending on answer ( Usually a point system but maybe here a Boolean would work, I think)
     -  Model learns from mistake and recalibrates.
6. **Evaluate and Tune Model**
   - Test model on test data to see accuracy.
   - Quantify and visualise accuracy, precision, recall (F1 Score)
8. **Success and Report!**
   -  We can maybe show off here with visualisations and UI? He wants very very little words.
