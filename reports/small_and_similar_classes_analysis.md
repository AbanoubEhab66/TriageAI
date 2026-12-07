# Small and similar classes (validation)

Small classes (validation support < 150): General Inquiry (35), Human Resources (52), Returns and Exchanges (123), Sales and Pre-Sales (76), Service Outages and Maintenance (100).

## F1 per class

| queue                           |   LinearSVC__uni_bi__C3.0 |   LogReg__uni_bi__C100 |   LogReg_balanced__uni_bi__C30 |   LogReg_balanced__uni_bi__C300 |   NaiveBayes__uni_bi__alpha0.001 |   support |
|:--------------------------------|--------------------------:|-----------------------:|-------------------------------:|--------------------------------:|---------------------------------:|----------:|
| Billing and Payments            |                     0.855 |                  0.869 |                          0.858 |                           0.86  |                            0.813 |       238 |
| Customer Service                |                     0.629 |                  0.62  |                          0.611 |                           0.625 |                            0.572 |       361 |
| General Inquiry                 |                     0.724 |                  0.56  |                          0.724 |                           0.702 |                            0.571 |        35 |
| Human Resources                 |                     0.729 |                  0.658 |                          0.682 |                           0.674 |                            0.575 |        52 |
| IT Support                      |                     0.653 |                  0.641 |                          0.637 |                           0.646 |                            0.583 |       292 |
| Product Support                 |                     0.627 |                  0.628 |                          0.631 |                           0.634 |                            0.602 |       462 |
| Returns and Exchanges           |                     0.769 |                  0.733 |                          0.749 |                           0.742 |                            0.657 |       123 |
| Sales and Pre-Sales             |                     0.661 |                  0.645 |                          0.652 |                           0.667 |                            0.62  |        76 |
| Service Outages and Maintenance |                     0.777 |                  0.783 |                          0.784 |                           0.8   |                            0.736 |       100 |
| Technical Support               |                     0.703 |                  0.7   |                          0.687 |                           0.695 |                            0.664 |       711 |

## Recall of the small classes

run                              LinearSVC__uni_bi__C3.0  LogReg__uni_bi__C100  LogReg_balanced__uni_bi__C30  LogReg_balanced__uni_bi__C300  NaiveBayes__uni_bi__alpha0.001
queue                                                                                                                                                                      
General Inquiry                                    0.600                 0.400                         0.600                          0.571                           0.457
Human Resources                                    0.596                 0.500                         0.577                          0.558                           0.404
Returns and Exchanges                              0.691                 0.602                         0.691                          0.691                           0.528
Sales and Pre-Sales                                0.553                 0.526                         0.592                          0.618                           0.526
Service Outages and Maintenance                    0.750                 0.720                         0.760                          0.780                           0.640

## Errors inside the four overlapping queues (Technical Support, Product Support, Customer Service, IT Support)

                           run  errors  errors_inside_similar_4  share_inside_similar_4_pct
  LogReg_balanced__uni_bi__C30     781                      537                        68.8
       LinearSVC__uni_bi__C3.0     754                      526                        69.8
 LogReg_balanced__uni_bi__C300     765                      525                        68.6
          LogReg__uni_bi__C100     773                      535                        69.2
NaiveBayes__uni_bi__alpha0.001     876                      587                        67.0
