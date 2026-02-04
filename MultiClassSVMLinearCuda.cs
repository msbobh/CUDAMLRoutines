// MultiClassSVMLinearCuda.cs
// Summary: GPU-accelerated linear multiclass SVM using the CUDA gpu_svm.dll core.

using System;
using System.Diagnostics;
using YourNamespace.Interop;
using Accord.Statistics.Analysis;

namespace YourNamespace.Models
{
    public class MultiClassSVMLinearCuda
    {
        public GeneralConfusionMatrix? GCM { get; private set; }
        public double Accuracy { get; private set; }
        public double? Precision { get; private set; }
        public TimeSpan Elapsed { get; private set; }
        public string RunTime { get; private set; } = string.Empty;

        private double[]? _weights;
        private double[]? _biases;
        private int _numClasses;
        private int _numFeatures;

        public MultiClassSVMLinearCuda(
            in double[][] features,
            in int[] labels,
            int numClasses,
            int epochs = 10,
            double learningRate = 1e-3,
            double C = 1.0)
        {
            var sw = Stopwatch.StartNew();

            int numSamples;
            double[] flat = ArrayUtils.Flatten(features, out numSamples, out _numFeatures);

            if (labels.Length != numSamples)
                throw new ArgumentException("Labels length must match number of samples.");

            _numClasses = numClasses;
            _weights = new double[_numClasses * _numFeatures];
            _biases = new double[_numClasses];

            int status = GpuSvmNative.TrainLinearMultiClassSVM(
                flat,
                labels,
                numSamples,
                _numFeatures,
                _numClasses,
                epochs,
                learningRate,
                C,
                _weights,
                _biases);

            sw.Stop();
            Elapsed = sw.Elapsed;
            RunTime = sw.Elapsed.ToString(@"hh\:mm\:ss\.fff");

            if (status != 0)
                throw new InvalidOperationException($"CUDA training failed with status {status}.");

            int[] predicted = Predict(features);
            var cm = new GeneralConfusionMatrix(expected: labels, predicted: predicted);
            GCM = cm;
            Accuracy = cm.Accuracy;
            Precision = cm.Precision.Length > 0 ? cm.Precision[0] : (double?)null;
        }

        public int[] Predict(double[][] features)
        {
            if (_weights == null || _biases == null)
                throw new InvalidOperationException("Model not trained.");

            int numSamples;
            int numFeatures;
            double[] flat = ArrayUtils.Flatten(features, out numSamples, out numFeatures);

            if (numFeatures != _numFeatures)
                throw new ArgumentException("Feature dimension mismatch.");

            int[] predicted = new int[numSamples];

            int status = GpuSvmNative.PredictLinearMultiClassSVM(
                flat,
                numSamples,
                numFeatures,
                _numClasses,
                _weights,
                _biases,
                predicted);

            if (status != 0)
                throw new InvalidOperationException($"CUDA prediction failed with status {status}.");

            return predicted;
        }
    }
}
