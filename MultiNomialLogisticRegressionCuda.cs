// MultiNomialLogisticRegressionCuda.cs
// Summary: GPU-backed multinomial classifier wrapper; currently uses linear SVM CUDA core as a surrogate.

using System;
using System.Diagnostics;
using YourNamespace.Interop;

namespace YourNamespace.Models
{
    public class MultiNomialLogisticRegressionCuda
    {
        public double Accuracy { get; private set; }
        public double Precision { get; private set; }
        public TimeSpan Elapsed { get; private set; }
        public string RunTime { get; private set; } = string.Empty;

        private readonly MultiClassSVMLinearCuda _inner;

        public MultiNomialLogisticRegressionCuda(
            in double[][] features,
            in int[] labels,
            int numClasses,
            int epochs = 10,
            double learningRate = 1e-3,
            double C = 1.0)
        {
            var sw = Stopwatch.StartNew();

            // NOTE: This uses the linear SVM CUDA core; a true softmax/logistic CUDA kernel can be added later.
            _inner = new MultiClassSVMLinearCuda(features, labels, numClasses, epochs, learningRate, C);

            sw.Stop();
            Elapsed = sw.Elapsed;
            RunTime = "(h:m:s:ms)" + sw.Elapsed.ToString(@"hh\:mm\:ss\.fff");

            var cm = _inner.GCM;
            Accuracy = cm?.Accuracy ?? double.NaN;
            Precision = (cm != null && cm.Precision.Length > 0) ? cm.Precision[0] : double.NaN;
        }
    }
}
