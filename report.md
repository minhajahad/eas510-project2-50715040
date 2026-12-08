# Hotel Booking Cancellation Prediction Using Machine Learning



**Name:** Md Minhajul Karim

**Course:** EAS 510 – The Basics of AI  

**Semester:** Fall 2026



## 1. Abstract



Hotel booking cancellations introduce uncertainty in occupancy estimation, room availability, and operational planning. This project examines the effectiveness of machine learning in predicting cancellations from reservation related information. Three classification algorithms, Logistic Regression, Decision Tree, and Random Forest, were used and evaluated using a dataset containing 36,285 booking records and 17 columns.

The experimental procedure included data exploration, identification of irregular observations, feature preparation, categorical encoding, and model training. A stratified 70:30 train-test split was applied, with Logistic Regression serving as the baseline. Performance was evaluated using accuracy, precision, recall, F1-score, log loss, and confusion matrices.

Testing accuracies of 80.91%, 86.60%, and 90.02% were obtained for Logistic Regression, Decision Tree, and Random Forest, respectively. Random Forest also achieved a precision of 88.09%, recall of 80.43%, and F1-score of 84.09%. Feature importance and prediction error analysis provided further insight into the classification outcomes. Among the evaluated models, Random Forest demonstrated the strongest predictive performance. 



## 2. Introduction



Managing hotel reservations requires an understanding of future demand. Hotels depend on confirmed bookings when estimating occupancy, preparing rooms, scheduling employees, and allocating resources. Cancellations disrupt these estimates, particularly when insufficient time remains to offer the available rooms to other customers. Anticipating such events could support more informed operational decisions.

Historical reservation records contain information that may help distinguish bookings likely to be canceled from those expected to remain confirmed. Customer history, reservation timing, room preferences, booking channels, and special requests can collectively provide information that may not be apparent when examined individually.

The central research question of this investigation is whether reservation characteristics can be used to predict hotel booking cancellations.

I selected this problem because it connects fundamental machine learning concepts with a practical application in the hospitality industry. The dataset also provides an opportunity to work with numerical and categorical variables, investigate irregular observations, and compare algorithms with different learning mechanisms.

The scope of the investigation is restricted to binary classification using the selected historical dataset. Developing a commercial prediction system, determining optimal overbooking policies, and measuring financial benefits are outside the scope of the project.



## 3. Background and Related Work



Predicting whether a reservation will be canceled is a supervised classification task. Historical observations provide both the input characteristics and the corresponding outcomes, allowing an algorithm to learn relationships that can subsequently be applied to unseen reservations.

António et al. [1] investigated hotel booking cancellation prediction in the context of reducing uncertainty and improving revenue management. Their research illustrates the practical relevance of predictive analytics in hospitality and provides a foundation for examining cancellation behavior through reservation data.

Logistic Regression is commonly used for classification rather than continuous numerical prediction. It estimates the probability of an observation belonging to a particular class through a mathematical relationship between its input features and the target outcome [2]. Its relatively straightforward structure makes it appropriate as a baseline against which more complex algorithms can be evaluated.

Classification through a Decision Tree involves dividing observations into smaller groups according to conditions established from feature values. Each division attempts to separate the target classes more effectively until a prediction is reached [3]. This approach can represent nonlinear relationships without requiring numerical features to be standardized. But a sufficiently complex tree may learn characteristics specific to the training observations rather than patterns that remain useful for unseen data.

An ensemble of decision trees forms the basis of Random Forest. Individual trees are constructed using randomness in training observations and feature selection, after which their predictions are combined [4]. The purpose of this arrangement is to reduce dependence on the behavior of any single tree. Comparing Random Forest with Decision Tree therefore provides an opportunity to examine whether ensemble learning improves predictive performance.



## 4. Data

### 4.1 Dataset Source



The data was obtained from Dataset 3 of the Hotel Booking Cancellation Prediction GitHub repository maintained by Ali Soliman [5]. The downloaded file, `booking.csv`, contains 36,285 observations and 17 original columns. A potentially corresponding original dataset is available on Kaggle [6] and is associated with the GNU Lesser General Public License version 3.0. Copies of the official [LGPL-3.0](data/lgpl-3.0.txt) and [GPL-3.0](data/gpl-3.0.txt) license documents are included in the repository [7].

Because of the manageable dataset size, the complete file is used for the default execution and the experiments presented in this report. It is located at `data/sample/booking.csv`. No reduced sample or separate full-data configuration was prepared.



### 4.2 Dataset Features



Each observation represents an individual hotel reservation. The recorded variables describe guest information, length of stay, selected accommodation, previous reservation history, and other booking characteristics.



| Feature | Description |

|---|---|

| Booking_ID | Unique booking identifier |

| number of adults | Number of adult guests |

| number of children | Number of child guests |

| number of weekend nights | Number of weekend nights booked |

| number of week nights | Number of weekday nights booked |

| type of meal | Selected meal plan |

| car parking space | Parking space requirement |

| room type | Reserved room category |

| lead time | Time between booking and expected arrival |

| market segment type | Booking market segment |

| repeated | Repeated guest indicator |

| P-C | Previous canceled bookings |

| P-not-C | Previous non-canceled bookings |

| average price | Average booking price |

| special requests | Number of special requests |

| date of reservation | Recorded reservation date |

| booking status | Cancellation outcome |



The dependent variable, `booking status`, contains the categories `Canceled` and `Not_Canceled`. The remaining booking characteristics were considered as potential predictors, except for the booking identifier.



### 4.3 Data Quality and Cleaning



An initial examination of the dataset involved inspecting its dimensions, data types, missing values, duplicate rows, and categorical values. Although no missing entries or duplicate observations were detected in the original file, several irregularities became apparent during further examination.



| Data Quality Check | Number of Records |

|---|---:|

| Missing original values | 0 |

| Duplicate rows | 0 |

| Invalid dates | 37 |

| Bookings with zero price | 545 |

| Bookings with zero guests | 0 |

| Bookings with zero nights | 78 |



All 37 invalid dates corresponded to February 29, 2018. Since 2018 was not a leap year, these entries could not be interpreted as valid calendar dates. I retained the affected reservations because the remaining information was available and potentially useful. Their extracted year and month were assigned the values 2018 and 2, respectively, while the day was represented as zero. Reservations with zero price and zero nights were not removed. Without additional information from the data provider, it was not possible to establish whether these values represented errors, complimentary arrangements, or other booking circumstances. The `Booking_ID` column was excluded because its primary function is to identify individual records. No observations were deleted during cleaning, leaving the dataset with its original 36,285 rows.



### 4.4 Exploratory Data Analysis



Before developing the classification models, I examined the distribution of booking outcomes.



| Booking Status | Count | Percentage |

|---|---:|---:|

| Not Canceled | 24,396 | 67.23% |

| Canceled | 11,889 | 32.77% |

| Total | 36,285 | 100.00% |



![Distribution of canceled and non-canceled hotel bookings](results/sample/booking_distribution.png)



*Figure 1. Distribution of hotel booking status.*



Approximately two-thirds of the reservations belong to the non-canceled category. A classifier that always predicts non-cancellation could therefore obtain approximately 67.23% accuracy based on the overall distribution while failing to identify any actual cancellations.



Further examination focused on the differences in lead time, average price, and special requests between the two categories.



| Booking Status | Mean Lead Time | Mean Average Price | Mean Special Requests |

|---|---:|---:|---:|

| Canceled | 139.22 | 110.58 | 0.33 |

| Not Canceled | 58.93 | 99.93 | 0.76 |



The difference in average lead time was particularly noticeable. Canceled reservations were associated with a substantially longer interval between booking and expected arrival. Non-canceled reservations contained more special requests on average, while canceled reservations had a higher mean price. Seasonal differences were also observed in the recorded monthly cancellation percentages. July had the highest percentage at 44.98%, whereas January recorded the lowest at 2.37%. These percentages describe the selected observations and should not be interpreted as universal seasonal cancellation rates. An examination of market segments identified cancellation percentages of 36.51% for online reservations, 29.95% for offline reservations, and 10.91% for corporate reservations. Complimentary bookings recorded no cancellations in the dataset.



The supporting numerical results are retained in the following files:



- [Booking Distribution](results/sample/booking_distribution.csv)

- [Booking Characteristics](results/sample/booking_characteristics.csv)

- [Monthly Booking Status](results/sample/monthly_booking_status.csv)

- [Market Segment Status](results/sample/market_segment_status.csv)



## 5. Methodology

### 5.1 Feature Preparation



Preparing the data for classification required converting categorical information and reservation dates into suitable numerical representations. The target categories were encoded as 0 for `Not_Canceled` and 1 for `Canceled`.  Year, month, and day were extracted from the reservation date. Once these numerical components had been created, the original date column was excluded from the feature matrix. One-hot encoding was applied to the meal plan, room type, and market segment variables using `pd.get_dummies()`. Separate indicator columns were produced for the categories.



### 5.2 Data Splitting and Scaling



To evaluate performance on unseen observations, I divided the dataset into training and testing subsets using a 70:30 ratio. Stratification was enabled to preserve approximately the same distribution of booking outcomes in both subsets. The random state was set to 42, and identical subsets were used for each algorithm. Maintaining consistent training and testing observations allowed differences in performance to be examined without introducing variation from different data splits.



StandardScaler was applied to the features used by Logistic Regression. The scaler was fitted exclusively on the training subset, ensuring that the testing observations did not contribute to the calculation of feature means and standard deviations. The fitted transformation was subsequently applied to the testing subset. Decision Tree and Random Forest were trained using the unscaled features because their classification procedures depend on feature-based splitting conditions rather than the relative numerical magnitude of different variables.



### 5.3 Experimental Configuration



The comparison began with Logistic Regression as the reference model. Decision Tree was subsequently introduced to examine the effect of nonlinear classification rules. Random Forest extended this investigation by combining multiple trees.



| Configuration | Value |

|---|---|

| Training proportion | 70% |

| Testing proportion | 30% |

| Random state | 42 |

| Stratified splitting | Enabled |

| Logistic Regression maximum iterations | 1000 |

| Decision Tree random state | 42 |

| Random Forest number of estimators | 100 |

| Random Forest random state | 42 |



Parameters not explicitly configured were retained at their library defaults. The investigation concentrated on differences between the selected algorithms rather than extensive hyperparameter optimization.



The settings and implementation are available in [config.py](config.py) and [src/pipeline.py](src/pipeline.py), respectively.



### 5.4 Evaluation Metrics



Several evaluation measures were selected because no single metric provides a complete description of classification performance. Precision is relevant when incorrect cancellation predictions could influence room availability decisions. Recall addresses the contrasting concern of actual cancellations remaining undetected. F1-score considers both measures together. Log loss was included to examine prediction confidence. Incorrect predictions receive a greater penalty when the probability assigned to the incorrect outcome is high. Confusion matrices were generated to distinguish the individual categories of correct and incorrect predictions. Training and testing accuracy and loss were recorded to examine the behavior of each algorithm beyond its final classification score.



### 5.5 Validation and Leakage Safeguards



Although feature scaling was fitted exclusively on the training data, categorical encoding was performed before the train-test split. All three models were evaluated using the same testing subset without a separate validation set or cross-validation.



## 6. Results



### 6.1 Classification Performance



Testing results for the baseline and comparison algorithms are presented in Table 1. Precision, recall, and F1-score refer specifically to the cancellation class.



**Table 1. Classification performance on the 30% testing subset.**



| Model | Accuracy | Precision | Recall | F1-score |

|---|---:|---:|---:|---:|

| Logistic Regression (Baseline) | 0.8091 | 0.7398 | 0.6440 | 0.6885 |

| Decision Tree | 0.8660 | 0.7926 | 0.8004 | 0.7965 |

| Random Forest | 0.9002 | 0.8809 | 0.8043 | 0.8409 |



![Grouped bar chart comparing recall, precision, F1-score, and accuracy across three models](results/sample/classification_report_comparison_for_three_models.png)



*Figure 2. Classification metrics comparison for the three models.*



I prepared Figure 2 manually using Microsoft Excel and Microsoft Word, based on the numerical results obtained from the experiment, and saved the completed chart as an image.

Decision Tree improved classification accuracy and recall compared with Logistic Regression. Random Forest achieved the strongest overall performance, with a considerable improvement in precision but only a slight increase in recall compared to Decision Tree. This indicates that Random Forest was more effective at reducing incorrect cancellation predictions.

The underlying measurements are available in [classification_results.csv](results/sample/classification_results.csv).



### 6.2 Training and Testing Accuracy



Examining performance on both subsets provided additional information about the generalization behavior of the models.



**Table 2. Training and testing accuracy.**



| Model | Training Accuracy | Testing Accuracy |

|---|---:|---:|

| Logistic Regression | 0.8034 | 0.8091 |

| Decision Tree | 0.9944 | 0.8660 |

| Random Forest | 0.9944 | 0.9002 |



![Bar chart comparing training and testing accuracy for each classification model](results/sample/training_testing_accuracy.png)



*Figure 3. Training and testing accuracy comparison.*



Only a small difference separated the training and testing performance of Logistic Regression. Its testing accuracy was slightly higher, indicating that the model did not exhibit a substantial training-testing performance gap under the selected split. Decision Tree achieved nearly perfect training accuracy but recorded a reduction of 12.84 percentage points on the testing subset. Such a difference is consistent with overfitting.



Although Random Forest obtained the same training accuracy as Decision Tree, its testing accuracy was higher. The resulting gap decreased to 9.42 percentage points, indicating improved generalization without completely eliminating the difference between training and testing performance.



The recorded values are provided in [accuracy_results.csv](results/sample/accuracy_results.csv).



### 6.3 Training and Testing Loss



Probability-based evaluation revealed differences that were not fully represented by classification accuracy.



**Table 3. Training and testing log loss.**



| Model | Training Loss | Testing Loss |

|---|---:|---:|

| Logistic Regression | 0.4272 | 0.4164 |

| Decision Tree | 0.0109 | 4.6694 |

| Random Forest | 0.0716 | 0.2692 |



Decision Tree produced the lowest training loss, but its testing loss increased considerably. This was an unfavorable outcome because its improvement in classification accuracy over the baseline was accompanied by less reliable probability predictions. The large testing loss is consistent with incorrect classifications receiving excessive prediction confidence. Random Forest achieved a considerably lower testing loss, suggesting that combining multiple trees improved probability-based performance in addition to classification accuracy.



The corresponding data is stored in [loss_results.csv](results/sample/loss_results.csv).



### 6.4 Confusion Matrices



![Confusion matrices showing predicted and actual booking outcomes for all three models](results/sample/confusion_matrices.png)



*Figure 4. Confusion matrices for Logistic Regression, Decision Tree, and Random Forest.*



Four possible outcomes are represented in each matrix. Correctly classified reservations appear as true positives or true negatives, while missed cancellations and incorrect cancellation predictions appear as false negatives and false positives, respectively. In hotel operations, these errors have different implications. A false negative leaves a potential cancellation unidentified. A false positive may lead management to anticipate room availability that does not materialize. The matrices provide a direct view of these classification outcomes and complement the proportional measurements presented in Table 1.



### 6.5 Feature Importance



Understanding the features used by the algorithms was another objective of the investigation. The five highest-ranked features were visualized separately for each model.



![Horizontal bar chart of the five largest absolute Logistic Regression coefficients](results/sample/lr_importance.png)



*Figure 5. Logistic Regression feature importance.*



For Logistic Regression, importance was represented using the absolute values of the fitted coefficients. Since the numerical features were standardized before fitting, the coefficient magnitudes provide an indication of their relative influence within the model. Taking absolute values removes the distinction between positive and negative relationships.



![Horizontal bar chart showing the five highest Decision Tree feature importance values](results/sample/dt_importance.png)



*Figure 6. Decision Tree feature importance.*



The Decision Tree ranking was obtained from the model's feature importance attribute. Its values reflect the contribution of individual features to the splitting decisions used during construction of the tree.



![Horizontal bar chart showing the five highest Random Forest feature importance values](results/sample/rf_importance.png)



*Figure 7. Random Forest feature importance.*



These importance measures are model-specific. Absolute regression coefficients and tree-based importance scores do not represent identical quantities, so their numerical magnitudes should not be compared directly across algorithms.



The complete feature rankings are retained in [lr_importance.csv](results/sample/lr_importance.csv), [dt_importance.csv](results/sample/dt_importance.csv), and [rf_importance.csv](results/sample/rf_importance.csv).



### 6.6 Prediction Error Analysis



Rather than limiting the evaluation of Random Forest to aggregate metrics, I examined characteristics of correctly and incorrectly classified testing observations. The comparison focused on three numerical variables.



**Table 4. Mean booking characteristics by Random Forest prediction outcome.**



| Prediction Outcome | Mean Lead Time | Mean Average Price | Mean Special Requests |

|---|---:|---:|---:|

| Incorrect | 71.11 | 110.48 | 0.51 |

| Correct | 87.14 | 102.24 | 0.63 |



Incorrect predictions were associated with shorter average lead times, higher prices, and fewer special requests than correct predictions. These differences identify characteristics worth investigating when examining the circumstances under which classification becomes more difficult. As both types of incorrect predictions were grouped together, the analysis does not distinguish between the characteristics of missed cancellations and incorrectly predicted cancellations.



The saved comparison is available in [error_analysis.csv](results/sample/error_analysis.csv).



## 7. Discussion



### 7.1 Interpretation of Findings



The investigation provides evidence that reservation information contains useful patterns for predicting booking outcomes. The improvement achieved by the tree-based methods suggests that cancellation behavior may involve interactions between variables that are not adequately represented by the linear decision boundary of Logistic Regression. But additional model complexity does not necessarily produce a uniformly better outcome. The Decision Tree experiment illustrates this concern through its poor testing loss. A model may correctly classify a larger proportion of reservations while providing probability estimates that are less dependable.



For practical applications, the choice of evaluation measure depends on how predictions will be used. A hotel seeking to identify as many potential cancellations as possible may prioritize recall. Where incorrect cancellation predictions could result in inappropriate room allocation decisions, precision may be more important.



### 7.2 Limitations



Several aspects of the dataset restrict the interpretation of the findings. Information concerning the geographical location, individual hotels, collection procedures, and customer population is limited. It is therefore difficult to determine whether the observations adequately represent other hospitality environments. Reservation dates were interpreted using mixed-format parsing. Where the order of numerical date components was ambiguous, the selected parsing convention may have influenced the extracted features. The decision to retain unusual prices and lengths of stay was made without independent confirmation of their meaning. Historical booking information may also change over time as customer preferences, economic conditions, and hotel policies evolve. Another concern is whether every predictor would be available at the intended time of prediction. The dataset alone does not establish the precise timing of all recorded information. A practical implementation would require confirming that no feature depends on events occurring after a cancellation decision.



### 7.3 Implementation and Lessons Learned



Moving the original Google Colab notebook into a standalone Python implementation introduced a dependency installation problem. The initially selected version of Pandas could not be installed successfully under Python 3.14 on Windows. 

Installation instructions, package versions, and execution commands are documented in [README.md](README.md).



### 7.4 Future Improvements



Future work could evaluate the models using different training and testing splits to determine whether their performance remains consistent. Adjusting the model parameters may help reduce overfitting. Testing the models on additional hotel booking datasets could also help determine whether the findings are applicable to other hotels.



## 8. Conclusion



This project examined hotel booking cancellation prediction through a comparison of Logistic Regression, Decision Tree, and Random Forest. The experimental findings identified Random Forest as the strongest of the three evaluated approaches, with a testing accuracy of 90.02% and an F1-score of 84.09%. Its performance illustrates the potential benefit of ensemble learning for the selected reservation data. Overfitting and limitations in data preparation and validation may affect the reliability of the results. Further testing is needed before applying the model to real-world hotel bookings.



## 9. References



[1] António, N., de Almeida, A., and Nunes, L. (2017). Predicting hotel booking cancellations to decrease uncertainty and increase revenue. *Tourism & Management Studies*, 13(2), 25–39. DOI: 10.18089/tms.2017.13203.



[2] Scikit-learn. Logistic Regression documentation.  

https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html



[3] Scikit-learn. Decision Trees documentation.  

https://scikit-learn.org/stable/modules/tree.html



[4] Scikit-learn. Random Forest Classifier documentation.  

https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html



[5] Soliman, A. Hotel Booking Cancellation Prediction. GitHub repository, Dataset 3.  

https://github.com/Ali-Soliman-I/hotel-booking-cancellation-prediction



[6] Hotel Booking Cancellation Prediction. Kaggle. Potential original dataset source.  

https://www.kaggle.com/datasets/youssefaboelwafa/hotel-booking-cancellation-prediction



[7] Free Software Foundation. GNU Lesser General Public License, Version 3.  

https://www.gnu.org/licenses/lgpl-3.0.html



## 10. Contributions and AI Assistance



This was an individual project. My contributions included data exploration, preprocessing, model implementation, performance evaluation, feature importance analysis, prediction error analysis, repository organization, and drafting the final report and README.



I used OpenAI ChatGPT to assist with project planning, understanding certain machine learning concepts, debugging errors encountered during development, converting the notebook into a standalone implementation, and properly formatting and refining the report and README based on my own drafts.



I verified the implementation by reviewing the outputs, and comparing the standalone program's evaluation metrics with the original notebook results.

