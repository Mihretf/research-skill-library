# to test an anomaly detector, in this file we create a data with anomalies that we already know which rows are anomalies. we can score the anomaly detector then based on how many rows that are incorrect did it catch fully, see if it raised any false alarms as well, we are planting anomalies in a controlled manner to see the strength of our developed system

import numpy as np

def make_data(
        n=1000,  #this is the number of rows or samples we have
        d= 500, # this is the number of columns or features we have
        n_anomalies=20, # this is the number of rows we corrupt
        strength=3.0, # this how hard we push those rows in our corrupted data, its like the knob we adjust
        seed=0, # this makes our randomness repeatable, accorss ddifferent computers if needed to check reproducibilty
        mode="shared" # "shared" = all anomalies get the same tilt (a team), "independent" = each gets its own tilt
):
    rng = np.random.default_rng(seed) # this our random number generator

    # these are our edge cases or the bad inputs we are trying to guard our system against 
    if n_anomalies>n:
        raise ValueError("n_anomalies cant not be larger than n") # the anomalies that we set our rows cant be greater than our entire sample or the rows that we have
    if strength <0:
        raise ValueError("the number of strength must be >= to zero")

    X= rng.standard_normal((n,d))
    # we are creating a matrix X with two things the nXd, the number of rows or features and the columns, n rows, d columns...  the standard normal is it calling to a gaussian distribition or what, to what type of distribution is it calling to and why is it callig to those kinds of distribution


    # here we are setting up our anomalies that we will use to check if our system is working or not in catching the anomalies we built, we are building sort of dynamic anomalies because we need to check for which anaomalies is this working and also failing, in real life say we are checking our system for 1m , 10m or 50m data or we are planting 10 anomalies, 15 or 20 and check if our system catches these things, we let the anomalies tilt a little bit in a controlled direction like increase the strength of the anomalies, we vary the strength of the tilt to find where the system stop catching it. 
    if mode not in ("shared", "independent"):
        raise ValueError("mode must be 'shared' or 'independent'")
        # same guard style as your other two: reject typos like "indepndent"

    if mode == "shared":
        u= rng.standard_normal(d) # we are choosing a random recipe of 500 numbers
        u = u/ np.linalg.norm(u) # the recipe or the values we choose above, we are going to be shrinking them to length 1, because if we dont shrink them to one there will be hidden values that our table is considering and not the correct strength
        # unchanged from before, and drawn in the SAME order, so seed 0
        # gives exactly the same data as all your old results

    idx = rng.choice(n, size=n_anomalies, replace=False) # picking 20 different row numbers, so we go without replacing them because we dont want to count them twice

    if mode == "shared":
        X[idx] += strength * u # we are now adding the disguises we created above to the 20 indexes we choose randomly, this is our planting step
        # all 20 rows get the same tilt (the team)
    else:
        dirs = rng.standard_normal((n_anomalies, d))
        # 20 rows x 500 columns: a DIFFERENT random tilt for each anomaly
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        # shrink EACH row of dirs to length 1, the same job as u / norm(u)
        # axis=1 = measure the length of each row separately (20 lengths)
        # keepdims=True = keep the result as a 20x1 column, so numpy divides
        #                 row 0 by length 0, row 1 by length 1, and so on
        X[idx] += strength * dirs
        # row idx[0] gets tilt 0, row idx[1] gets tilt 1... (no team)

    labels = np.zeros(n, dtype=int)
    labels[idx] =1  # this is our say answer key, after our detector guesses the answer we will compare it against this key to count the catches and see false alarms.

    return X, labels
