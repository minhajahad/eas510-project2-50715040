\# Hotel Booking Cancellation Prediction Using Machine Learning



\*\*Name:\*\* Md Minhajul Karim



\## Introduction



This project investigates the use of machine learning to predict hotel booking cancellations based on booking-related information. Logistic Regression is used as the baseline model and compared with Decision Tree and Random Forest using accuracy, precision, recall, F1-score, and log loss.



The detailed methodology, results, and discussion are presented in the \[Final Project Report](report.md).



\## Brief Results Summary



Random Forest achieved the highest testing accuracy of 90.02%, followed by Decision Tree at 86.60% and Logistic Regression at 80.91%. Random Forest also achieved the highest precision, recall, and F1-score among the three models.



\## Environment



The project was tested in the following environment:



\- Operating System: Windows 11 (Build 26300)

\- Python: 3.14.7

\- Pandas: 3.1.2

\- NumPy: 2.5.5

\- Scikit-learn: 1.9.1

\- Matplotlib: 3.11.2

\- Seaborn: 0.13.2



All package versions are specified in \[requirements.txt](requirements.txt). No additional system packages are known to be required in the tested environment.



\## Exact Commands



Clone the repository:



```bash

git clone https://github.com/minhajahad/eas510-project2-50715040.git

cd eas510-project2-50715040

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate the virtual environment on Windows using Git Bash:



```bash

source .venv/Scripts/activate

```



For Linux:



```bash

source .venv/bin/activate

```



Install the required dependencies:



```bash

python -m pip install -r requirements.txt

```



Run the project:



```bash

python main.py

```



\## Expected Outputs



| Model | Accuracy | Precision | Recall | F1-score |

|---|---:|---:|---:|---:|

| Logistic Regression | 0.8091 | 0.7398 | 0.6440 | 0.6885 |

| Decision Tree | 0.8660 | 0.7926 | 0.8004 | 0.7965 |

| Random Forest | 0.9002 | 0.8809 | 0.8043 | 0.8409 |



The program prints the experimental results and saves numerical results and figures in \[results/sample/](results/sample/).



\- \[Classification Results](results/sample/classification\_results.csv)

\- \[Training and Testing Accuracy](results/sample/accuracy\_results.csv)

\- \[Training and Testing Loss](results/sample/loss\_results.csv)

\- \[Confusion Matrices](results/sample/confusion\_matrices.png)

\- \[Classification Metrics Comparison](results/sample/classification\_report\_comparison\_for\_three\_models.png)



The classification metrics comparison chart was created manually using the values from classification\_results.csv.



The standalone implementation reproduced the original notebook results to four decimal places in the tested environment. Numerical variation across operating systems has not been measured.



\## Resources and Data



The dataset was obtained from Dataset 3 of the \[Hotel Booking Cancellation Prediction repository](https://github.com/Ali-Soliman-I/hotel-booking-cancellation-prediction) by Ali Soliman.



The dataset contains 36,285 booking records and 17 original columns. The complete dataset is stored in `data/sample/booking.csv` and is used for the default execution. Since the complete dataset is used, a separate full-data execution mode is not required.



The potential original \[Kaggle dataset](https://www.kaggle.com/datasets/youssefaboelwafa/hotel-booking-cancellation-prediction) is associated with LGPL-3.0. The license reference documents are included below:



\- \[GNU LGPL v3.0](data/lgpl-3.0.txt)

\- \[GNU GPL v3.0](data/gpl-3.0.txt)



The applicability of this license to the exact GitHub dataset has not been conclusively verified.



\- Measured execution time: 15.666 seconds on Windows 11, excluding dependency installation.

\- Original DataFrame memory usage: 4.7 MB.

\- Peak program memory: 305.81 MiB.

\- GPU: Not required.

\- Internet access: Not required after setup.

\- External services and additional costs: None required.

