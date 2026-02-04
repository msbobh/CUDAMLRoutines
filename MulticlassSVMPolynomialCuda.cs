// MulticlassSVMPolynomialCuda.cs
// Summary: GPU-backed multiclass SVM wrapper labeled 'Polynomial'; currently uses linear CUDA core.

using System;
using System.Diagnostics;
using YourNamespace.Interop;
using Accord.Statistics.Analysis;

namespace YourNamespace.Models
{
    public class MulticlassSVMPolynomialCuda
    {
        public GeneralConfusionMatrix? ConfusionMatrix { get; private set; }
        public double[] Precision { get; private set; } = Array.Empty<double>();
        public double Accuracy { get; private set; }
        public TimeSpan Elapsed { get; private set; }
        public string RunTime { get; private set; } = string.Empty;

        private readonly MultiClassSVMLinearCuda _inner;

        public MulticlassSVMPolynomialCuda(
            in double[][] features,
            in int[] labels,
            int numClasses,
            int epochs = 10,
            double learningRate = 1e-3,
            double C = 1.0)
        {
            var sw = Stopwatch.StartNew();

            // NOTE: Placeholder: uses linear CUDA core; polynomial expansion can be added later.
            _inner = new MultiClassSVMLinearCuda(features, labels, numClasses, epochs, learningRate, C);

            sw.Stop();
            Elapsed = sw.Elapsed;
            RunTime = "(h:m:s:ms)" + sw.Elapsed.ToString(@"hh\:mm\:ss\.fff");

            ConfusionMatrix = _inner.GCM;
            Accuracy = _inner.Accuracy;
            Precision = _inner.GCM?.Precision ?? Array.Empty<double>();
        }
    }
}
