<img width="2151" height="1596" alt="image" src="https://github.com/user-attachments/assets/89152c5a-857b-496c-9071-7ea2f4be17bd" /><img width="2151" height="1596" alt="image" src="https://github.com/user-attachments/assets/b3618c34-4686-4108-878e-507041294cf3" /># EPSD-HOT
Hello everyone. This is the code implementation for the paper "EPSD-HOT: Ethereum Phishing Scam Detection by Higher-Order Topology." The core algorithm is implemented in `S_1-S_higher_order_rw - timesteamp.py`.
Using the "Ether6" case study from the paper as an example, the corresponding dataset is `Other_with_50_targets_with_time.csv`.
First, run `S_1-S_higher_order_rw - timesteamp.py`; this will generate data files (e.g., for the 24-hour timeframe) within the `Data` directory.
Next, run `1Generate_dataset.py` followed by `2Model_Classifications.py` to produce the results for the various classifiers.
