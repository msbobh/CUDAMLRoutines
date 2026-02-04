// MultiNomialPolyKernelCuda.cs
// Summary: GPU-backed multiclass classifier wrapper labeled 'PolyKernel_no_batches'; uses linear CUDA core.

using System;
using System.Diagnostics;
using YourNamespace.Interop;

namespace YourNamespace.Models
{
    public class MultiNomialPolyKernelCuda
    {
        public double Accuracy { get; private set; }
        public double Precision { get; private set; }
        public TimeSpan Elapsed { get; private set; }
        public string RunTime { get; private set; } = string.Empty;

        private readonly MultiClassSVMLinearCuda _inner;

        public MultiNomialPolyKernelCuda(
            in double[][] features,
            in int[] labels,
            int numClasses,
            int epochs = 10,
            double learningRate = 1e-3,
            double C = 1.0)
        {
            var sw = Stopwatch.StartNew();

            // NOTE: Uses the same linear CUDA core; polynomial feature expansion can be added later.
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
