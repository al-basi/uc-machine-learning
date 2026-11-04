# E0247: unit NN on the features with lpt and milpqn

Dev 0.98958 (0.99241, 0.98747, 0.98885), seed std 0.00021, averaged prediction 0.99301, 0.98832, 0.99015. Holdout 0.98883. Trained on A100, 129 min in total.

The test set before the run: logit blend at weight 0.1, dev gain at least 0.0002, positive in at least 2 of 3 years, holdout does not drop. Not met.

| 0.1 NN on | dev gain | per year | holdout gain |
|---|---|---|---|
| E0246 | +0.00015 | | +0.00013 |
| E0274 | +0.00013 | +0.00008, +0.00011, +0.00019 | +0.00012 |
| E0272 | +0.00013 | +0.00009, +0.00011, +0.00019 | +0.00010 |

The gain is positive in every year and on the holdout, and the public gain was +0.00011 (E0276 against E0272). Below the limit each time, so whether to use it is an open decision. It also needs a GPU in the notebook.
