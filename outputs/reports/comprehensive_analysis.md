# Face Recognition Model Analysis Report

**Generated:** 2025-08-21 22:08:34

## Performance Summary

| Model | Avg Inference (ms) | Peak Memory (MB) | Child-Adult Confusion | CoreML Ready |
|-------|-------------------|------------------|---------------------|-------------|
| buffalo_l | 386.0 | 54.6 | 0.000 | YES |
| buffalo_m | 340.6 | 31.6 | 0.000 | YES |
| buffalo_s | 229.1 | 18.2 | 0.000 | YES |
| glintr100 | 904.0 | 63.4 | 0.000 | YES |
| w600k_mbf | 256.1 | 19.4 | 0.000 | YES |

## Detailed Analysis

### buffalo_l

**Performance Metrics:**
- Average Inference Time: 386.0 ms
- Peak Memory Usage: 54.6 MB
- Detailed timing data: Not available (run evaluation to collect)

**Child-Adult Confusion Analysis:**
- Data not available (run evaluation with child-adult analysis enabled)

**CoreML Conversion:**
- Status: CONVERTED
- File: outputs\models\coreml\buffalo_l.mlmodel
- Size: 0.0 MB

---

### buffalo_m

**Performance Metrics:**
- Average Inference Time: 340.6 ms
- Peak Memory Usage: 31.6 MB
- Detailed timing data: Not available (run evaluation to collect)

**Child-Adult Confusion Analysis:**
- Data not available (run evaluation with child-adult analysis enabled)

**CoreML Conversion:**
- Status: CONVERTED
- File: outputs\models\coreml\buffalo_m.mlmodel
- Size: 0.0 MB

---

### buffalo_s

**Performance Metrics:**
- Average Inference Time: 229.1 ms
- Peak Memory Usage: 18.2 MB
- Detailed timing data: Not available (run evaluation to collect)

**Child-Adult Confusion Analysis:**
- Data not available (run evaluation with child-adult analysis enabled)

**CoreML Conversion:**
- Status: CONVERTED
- File: outputs\models\coreml\buffalo_s.mlmodel
- Size: 0.0 MB

---

### glintr100

**Performance Metrics:**
- Average Inference Time: 904.0 ms
- Peak Memory Usage: 63.4 MB
- Detailed timing data: Not available (run evaluation to collect)

**Child-Adult Confusion Analysis:**
- Data not available (run evaluation with child-adult analysis enabled)

**CoreML Conversion:**
- Status: CONVERTED
- File: outputs\models\coreml\glintr100.mlmodel
- Size: 0.0 MB

---

### w600k_mbf

**Performance Metrics:**
- Average Inference Time: 256.1 ms
- Peak Memory Usage: 19.4 MB
- Detailed timing data: Not available (run evaluation to collect)

**Child-Adult Confusion Analysis:**
- Data not available (run evaluation with child-adult analysis enabled)

**CoreML Conversion:**
- Status: CONVERTED
- File: outputs\models\coreml\w600k_mbf.mlmodel
- Size: 0.0 MB

---

## Deployment Recommendations

**Recommended Model (based on performance):** buffalo_s
- Fastest inference time: 229.1 ms
- Memory usage: 18.2 MB

**Next Steps:**
1. Convert recommended model to CoreML
2. Test on target iOS devices
3. Optimize for production deployment
