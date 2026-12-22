"""Trains the networks of all four models (simple, unicycle, docking, cartpole) at the same time, each in its own process.

The four train_<model>.py scripts are started in parallel. To keep the terminal readable, each child process
sends its progress bar and printed text to this parent process (via progress.py's ProgressHub), which draws one bar per
training run. Prints SUCCESS / FAILED for each script at the end.

Run:  python train_all.py        (from inside the Neural Networks folder)
"""
import os
import sys
import runpy
import multiprocessing

import progress

# Runs in a child process: redirect progress bars and print output to the parent, then execute the given training script
# exactly as if it had been started from the command line (run_name='__main__').
def run_script(script_name, slot, queue):
    # The parent owns the terminal: this process reports its progress bars and printed text to it,
    # so the two training runs never draw over each other.
    progress.attach_remote(queue, slot)
    writer = progress.QueueWriter(queue, slot)
    sys.stdout = sys.stderr = writer
    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(script_dir, script_name)
    os.chdir(script_dir)
    sys.path.insert(0, script_dir)
    try:
        runpy.run_path(script_path, run_name="__main__")
    finally:
        writer.flush()

# Main process: start the display hub, launch one process per script, wait for all of them and report the exit status.
if __name__ == "__main__":
    scripts = ["train_simple.py", "train_unicycle.py", "train_docking.py", "train_cartpole.py"]
    queue = multiprocessing.Queue()
    hub = progress.ProgressHub(queue).start()
    processes = []
    for slot, script in enumerate(scripts):
        p = multiprocessing.Process(target=run_script, args=(script, slot, queue), name=script)
        p.start()
        processes.append(p)
        hub.write(f"[Core Launcher] Initialized concurrent training process: {script} (PID {p.pid})")
    for p in processes:
        p.join()
    hub.stop()
    for p in processes:
        status = "SUCCESS" if p.exitcode == 0 else f"FAILED (exit code {p.exitcode})"
        print(f"[Core Launcher] Execution finished for {p.name} -> Status: {status}")
    print("\n")


# ● Training epoch 1500/1500 (Current Horizon 1): 100%|████████████████████████████████████████| 31500/31500 [1:01:19<00:00, 8.56batch/s]
                                                                                                                                       
# Test Loss (z-score space) = 0.0053                                                                                                     
# Test Normalized RMSE = 0.0218 (2.18%)                                                                                                  
# X Spatial Axis Deviation: 0.0151 (1.51%)                                                                                               
# Y Spatial Axis Deviation: 0.0158 (1.58%)                                                                                               
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 1.43e-06                                                                             
                                                                                                                                       
# [ONNX Generation] Export achieved successfully ^_^ !                                                                                   
# ● Training epoch 1500/1500 (Current Horizon 1): 100%|████████████████████████████████████████| 31500/31500 [1:01:25<00:00, 8.55batch/s]
                                                                                                                                       
# Test Loss (z-score space) = 0.0118
# Test Normalized RMSE = 0.0329 (3.29%)
# X Spatial Axis Deviation: 0.0217 (2.17%)
# Y Spatial Axis Deviation: 0.0248 (2.48%)
# θ Orientation Deviation:  0.4535 (45.35%)
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 2.38e-07


# ● Training epoch 800/800 (Current Horizon 1): 100%|████████████████████████████████████████| 84000/84000 [2:48:55<00:00, 8.29batch/s]  
                                                                                                                                       
# Test Loss (z-score space) = 0.0051                                                                                                   
# Test Normalized RMSE = 0.0216 (2.16%)                                                                                                
# X Spatial Axis Deviation: 0.0142 (1.42%)                                                                                             
# Y Spatial Axis Deviation: 0.0163 (1.63%)                                                                                             
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 3.10e-06                                                                           
                                                                                                                                     
# [ONNX Generation] Export achieved successfully ^_^ !                                                                                 
# ● Training epoch 800/800 (Current Horizon 1): 100%|████████████████████████████████████████| 84000/84000 [2:49:11<00:00, 8.27batch/s]
                                                                                                                                     
# Test Loss (z-score space) = 0.0106
# Test Normalized RMSE = 0.0330 (3.30%)
# X Spatial Axis Deviation: 0.0243 (2.43%)
# Y Spatial Axis Deviation: 0.0223 (2.23%)
# θ Orientation Deviation:  0.3990 (39.90%)
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 1.19e-06


# ● Training epoch 400/400 (Current Horizon 1): 100%|████████████████████████████████████████| 210000/210000 [8:04:42<00:00, 7.22batch/s]  
                                                                                                                                         
# Test Loss (z-score space) = 0.0039                                                                                                     
# Test Normalized RMSE = 0.0189 (1.89%)                                                                                                  
# X Spatial Axis Deviation: 0.0125 (1.25%)                                                                                               
# Y Spatial Axis Deviation: 0.0142 (1.42%)                                                                                               
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 3.10e-06                                                                             
                                                                                                                                       
# [ONNX Generation] Export achieved successfully ^_^ !                                                                                   
# ● Training epoch 400/400 (Current Horizon 1): 100%|████████████████████████████████████████| 210000/210000 [8:05:17<00:00, 7.21batch/s]
                                                                                                                                       
# Test Loss (z-score space) = 0.0089
# Test Normalized RMSE = 0.0304 (3.04%)
# X Spatial Axis Deviation: 0.0215 (2.15%)
# Y Spatial Axis Deviation: 0.0215 (2.15%)
# θ Orientation Deviation:  0.3550 (35.50%)
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 1.31e-06

                                                                                                                              
# ● Training epoch 200/200 (Current Horizon 1): 100%|████████████████████████████████████████| 525000/525000 [21:30:53<00:00, 6.78batch/s]   
                                                                                                                                           
# Test Loss (z-score space) = 0.0034                                                                                                      
# Test Normalized RMSE = 0.0169 (1.69%)                                                                                                   
# X Spatial Axis Deviation: 0.0112 (1.12%)                                                                                                
# Y Spatial Axis Deviation: 0.0127 (1.27%)                                                                                                
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 2.32e-06                                                                              
                                                                                                                                        
# [ONNX Generation] Export achieved successfully ^_^ !                                                                                    
# ● Training epoch 200/200 (Current Horizon 1): 100%|████████████████████████████████████████| 525000/525000 [21:32:04<00:00, 6.77batch/s]
                                                                                                                                        
# Test Loss (z-score space) = 0.0085
# Test Normalized RMSE = 0.0296 (2.96%)
# X Spatial Axis Deviation: 0.0207 (2.07%)
# Y Spatial Axis Deviation: 0.0212 (2.12%)
# θ Orientation Deviation:  0.3409 (34.09%)
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 8.34e-07

                                                                                                                                    
# ● Training epoch 100/100 (Current Horizon 1): 100%|████████████████████████████████████████| 1312500/1312500 [72:25:36<00:00, 5.03batch/s]  
                                                                                                                                            
# Test Loss (z-score space) = 0.0033                                                                                                        
# Test Normalized RMSE = 0.0167 (1.67%)                                                                                                     
# X Spatial Axis Deviation: 0.0112 (1.12%)                                                                                                  
# Y Spatial Axis Deviation: 0.0124 (1.24%)                                                                                                  
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 3.46e-06                                                                                
                                                                                                                                          
# [ONNX Generation] Export achieved successfully ^_^ !                                                                                      
# ● Training epoch 100/100 (Current Horizon 1): 100%|████████████████████████████████████████| 1312500/1312500 [72:37:00<00:00, 5.02batch/s]
                                                                                                                                          
# Test Loss (z-score space) = 0.0083
# Test Normalized RMSE = 0.0295 (2.95%)
# X Spatial Axis Deviation: 0.0206 (2.06%)
# Y Spatial Axis Deviation: 0.0211 (2.11%)
# θ Orientation Deviation:  0.3421 (34.21%)
# [ONNX Check] max |ONNX - PyTorch| on raw inputs = 2.62e-06
