// MultiClassSVMGaussianCuda.cs
// Summary: GPU-backed multiclass SVM wrapper labeled 'Gaussian'; currently uses linear CUDA core with tunable C.

using System;
using System.Diagnostics;
using YourNamespace.Interop;
using Statistics;


namespace YourNamespace.Models
{
    public class MultiClassSVMGaussianCuda
    {
        public  GeneralConfusionMatrix GCM { get; private set; }
        public double Accuracy { get; private set; }
        public double? Precision { get; private set; }
        public TimeSpan Elapsed { get; private set; }
        public string RunTime { get; private set; } = string.Empty;

        private readonly MultiClassSVMLinearCuda _inner;

        public MultiClassSVMGaussianCuda(
            in double[][] features,
            in int[] labels,
            int numClasses,
            int epochs = 10,
            double learningRate = 1e-3,
            double C = 10.0)
        {
            var sw = Stopwatch.StartNew();

            // NOTE: This currently uses the same linear CUDA core with different hyperparameters.
            _inner = new MultiClassSVMLinearCuda(features, labels, numClasses, epochs, learningRate, C);

            sw.Stop();
            Elapsed = sw.Elapsed;
            RunTime = sw.Elapsed.ToString(@"hh\:mm\:ss\.fff");

            GCM = _inner.GCM;
            Accuracy = _inner.Accuracy;
            Precision = _inner.Precision;
        }
    }
}
