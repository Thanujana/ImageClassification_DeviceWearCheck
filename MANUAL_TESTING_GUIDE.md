# 🧪 **MANUAL TESTING GUIDE - Step by Step**

## 🎯 **COMPLETE MANUAL TESTING PROCEDURE**

### **PHASE 1: SETUP VERIFICATION (5 minutes)**

#### **Step 1.1: Check Python Installation**
```bash
python --version
```
**Expected Output:** `Python 3.8.x` or higher

#### **Step 1.2: Verify Project Files**
```bash
dir
# or on Linux/Mac: ls -la
```
**Expected Files:**
- ✅ `device_classification_model.py`
- ✅ `train_device_model.py`
- ✅ `test_device_model.py`
- ✅ `quick_demo.py`
- ✅ `requirements.txt`

#### **Step 1.3: Check Dataset**
```bash
dir "Converrt Videos to Image Datastes\image_dataset_high_res"
```
**Expected Output:**
- ✅ `correctly_worn` folder
- ✅ `incorrectly_worn` folder

#### **Step 1.4: Count Images**
```bash
dir "Converrt Videos to Image Datastes\image_dataset_high_res\correctly_worn" /b | find /c /v ""
dir "Converrt Videos to Image Datastes\image_dataset_high_res\incorrectly_worn" /b | find /c /v ""
```
**Expected:** ~314 and ~301 images respectively

#### **Step 1.5: Run Setup Verification**
```bash
python verify_setup.py
```
**Expected Final Message:** `✅ VERIFICATION COMPLETE - READY TO PROCEED!`

---

### **PHASE 2: QUICK TRAINING TEST (30-40 minutes)**

#### **Step 2.1: Start Quick Demo**
```bash
python quick_demo.py
```

#### **Step 2.2: Monitor Training Progress**
**Watch for these key indicators:**

**Initial Output:**
```
🎯 QUICK DEMO - DEVICE CLASSIFICATION MODEL
============================================================
📁 STEP 1: Checking dataset...
✅ Dataset found!
   Correctly worn images: 314
   Incorrectly worn images: 301
   Total images: 615
```

**Training Progress:**
```
🚀 STEP 2: Quick training...
Training on device: cpu
Model parameters: 24,690,498

================================================================================
STARTING TRAINING
================================================================================
```

**Epoch Progress (Watch for improving accuracy):**
```
Epoch [1/10] (204.7s)
Train Loss: 0.7808, Train Acc: 71.75%
Val Loss: 0.6321, Val Acc: 68.85%
✅ New best model saved! Val Acc: 68.85%

Epoch [4/10] (204.2s)
Train Loss: 0.5547, Train Acc: 80.28%
Val Loss: 0.2422, Val Acc: 85.25%
✅ New best model saved! Val Acc: 85.25%

Epoch [6/10] (210.5s)
Train Loss: 0.2950, Train Acc: 90.04%
Val Loss: 0.0431, Val Acc: 100.00%
✅ New best model saved! Val Acc: 100.00%
```

#### **Step 2.3: Verify Training Completion**
**Expected Final Output:**
```
🎉 Training completed in 36.3 minutes
Best validation accuracy: 100.00%
✅ Quick training completed!
   Best validation accuracy: 100.00%

📈 STEP 3: Testing model...
🎯 Test Results:
   Accuracy: 1.0000 (100.00%)
   Precision: 1.0000
   Recall: 1.0000
   F1-Score: 1.0000
```

#### **Step 2.4: Check Generated Files**
```bash
dir *.pth
dir *.png
```
**Expected Files:**
- ✅ `quick_demo_model.pth` (trained model)
- ✅ `quick_demo_confusion_matrix.png` (evaluation plot)

---

### **PHASE 3: INFERENCE TESTING (10 minutes)**

#### **Step 3.1: Test with Demo Images**
```bash
python test_device_model.py --model quick_demo_model.pth --demo --show-images
```

#### **Step 3.2: Analyze Results**
**Expected Output Format:**
```
🎯 DEVICE CLASSIFICATION MODEL TESTING
============================================================
🎯 Running demo with 6 sample images
Model loaded from quick_demo_model.pth
Best validation accuracy: 100.00%

📊 PREDICTION RESULTS
================================================================================
 1. ✅ 16_frame_0000.jpg
     Predicted: correctly_worn (confidence: 0.994)
     Actual: correctly_worn
     Probabilities:
       correctly_worn: 0.994
       incorrectly_worn: 0.006
```

#### **Step 3.3: Verify Confidence Scores**
**Check that:**
- ✅ Confidence scores are > 0.8 (high confidence)
- ✅ Probabilities sum to 1.0
- ✅ Predictions match actual classes (when known)

#### **Step 3.4: Test Single Image**
```bash
# Find a sample image
dir "Converrt Videos to Image Datastes\image_dataset_high_res\correctly_worn" | findstr ".jpg" | head -1

# Test it (replace with actual filename)
python test_device_model.py --model quick_demo_model.pth --image "Converrt Videos to Image Datastes\image_dataset_high_res\correctly_worn\16_frame_0000.jpg" --show-images
```

**Expected Output:**
```
🔍 Testing image: Converrt Videos to Image Datastes\image_dataset_high_res\correctly_worn\16_frame_0000.jpg

📊 PREDICTION RESULTS
================================================================================
 1. ✅ 16_frame_0000.jpg
     Predicted: correctly_worn (confidence: 0.994)
     Actual: correctly_worn
```

---

### **PHASE 4: ACCURACY VALIDATION (15 minutes)**

#### **Step 4.1: Test Multiple Images**
```bash
python test_device_model.py --model quick_demo_model.pth --folder "Converrt Videos to Image Datastes\image_dataset_high_res\correctly_worn"
```

#### **Step 4.2: Calculate Accuracy Metrics**
**Monitor the final accuracy report:**
```
📈 ACCURACY: X/Y (Z.Z%)
```

#### **Step 4.3: Test Both Classes**
```bash
# Test correctly worn images
python test_device_model.py --model quick_demo_model.pth --folder "Converrt Videos to Image Datastes\image_dataset_high_res\correctly_worn"

# Test incorrectly worn images  
python test_device_model.py --model quick_demo_model.pth --folder "Converrt Videos to Image Datastes\image_dataset_high_res\incorrectly_worn"
```

#### **Step 4.4: Analyze Results**
**Check for:**
- ✅ High accuracy (>90%) on both classes
- ✅ Consistent confidence scores
- ✅ No systematic errors

---

### **PHASE 5: INTEGRATION TESTING (10 minutes)**

#### **Step 5.1: Test Python Integration**
Create a test file `test_integration.py`:
```python
from device_classification_model import DeviceClassificationInference
import os

# Test model loading
print("Loading model...")
classifier = DeviceClassificationInference('quick_demo_model.pth')
print("✅ Model loaded successfully")

# Test single prediction
test_image = "Converrt Videos to Image Datastes/image_dataset_high_res/correctly_worn/16_frame_0000.jpg"
if os.path.exists(test_image):
    result = classifier.predict_single_image(test_image)
    print(f"✅ Prediction: {result['predicted_class']} (confidence: {result['confidence']:.3f})")
else:
    print("❌ Test image not found")

print("✅ Integration test completed")
```

#### **Step 5.2: Run Integration Test**
```bash
python test_integration.py
```

**Expected Output:**
```
Loading model...
✅ Model loaded successfully
✅ Prediction: correctly_worn (confidence: 0.994)
✅ Integration test completed
```

---

### **PHASE 6: PERFORMANCE TESTING (5 minutes)**

#### **Step 6.1: Speed Test**
Create `speed_test.py`:
```python
import time
from device_classification_model import DeviceClassificationInference

classifier = DeviceClassificationInference('quick_demo_model.pth')
test_image = "Converrt Videos to Image Datastes/image_dataset_high_res/correctly_worn/16_frame_0000.jpg"

# Time multiple predictions
times = []
for i in range(10):
    start = time.time()
    result = classifier.predict_single_image(test_image)
    end = time.time()
    times.append(end - start)
    print(f"Prediction {i+1}: {end-start:.3f}s")

avg_time = sum(times) / len(times)
print(f"\nAverage prediction time: {avg_time:.3f}s")
print(f"Predictions per second: {1/avg_time:.1f}")
```

#### **Step 6.2: Run Speed Test**
```bash
python speed_test.py
```

**Expected Performance:**
- ✅ First prediction: ~2-5 seconds (model loading)
- ✅ Subsequent predictions: <1 second each
- ✅ Suitable for real-time monitoring

---

### **PHASE 7: ERROR HANDLING TEST (5 minutes)**

#### **Step 7.1: Test Invalid Inputs**
```bash
# Test non-existent image
python test_device_model.py --model quick_demo_model.pth --image "nonexistent.jpg"

# Test non-existent model
python test_device_model.py --model "nonexistent.pth" --demo

# Test empty folder
mkdir empty_folder
python test_device_model.py --model quick_demo_model.pth --folder "empty_folder"
rmdir empty_folder
```

#### **Step 7.2: Verify Error Messages**
**Expected Behavior:**
- ✅ Clear error messages
- ✅ No crashes
- ✅ Graceful handling of invalid inputs

---

### **PHASE 8: FINAL VALIDATION CHECKLIST**

#### **✅ Training Validation:**
- [ ] Model trains without errors
- [ ] Validation accuracy > 95%
- [ ] Training completes in reasonable time
- [ ] Model files are saved correctly

#### **✅ Inference Validation:**
- [ ] Model loads successfully
- [ ] Predictions are consistent
- [ ] Confidence scores are reasonable (>0.8)
- [ ] Both classes are predicted correctly

#### **✅ Performance Validation:**
- [ ] Prediction time < 1 second
- [ ] Memory usage is reasonable
- [ ] No memory leaks during batch processing

#### **✅ Integration Validation:**
- [ ] Python API works correctly
- [ ] Error handling is robust
- [ ] Documentation is accurate

#### **✅ Accuracy Validation:**
- [ ] Test accuracy matches training accuracy
- [ ] No significant bias toward either class
- [ ] Confidence scores correlate with accuracy

---

### **TROUBLESHOOTING COMMON ISSUES**

#### **Issue 1: Training Fails**
```bash
# Check dataset
python verify_setup.py

# Check memory
# Reduce batch_size in quick_demo.py if needed
```

#### **Issue 2: Low Accuracy**
```bash
# Train for more epochs
# Check dataset quality
# Verify image labels are correct
```

#### **Issue 3: Slow Performance**
```bash
# Check if using CPU vs GPU
# Reduce image size if needed
# Use lighter model architecture
```

#### **Issue 4: Import Errors**
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

---

### **SUCCESS CRITERIA**

**Your model passes manual testing if:**
- ✅ **Training Accuracy**: >95%
- ✅ **Test Accuracy**: >90%
- ✅ **Confidence Scores**: >0.8 average
- ✅ **Prediction Speed**: <1 second
- ✅ **Error Handling**: Graceful failures
- ✅ **Integration**: Python API works

**🎉 If all criteria are met, your model is ready for production deployment!**
