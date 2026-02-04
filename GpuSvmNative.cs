// GpuSvmNative.cs
// Summary: P/Invoke declarations for the gpu_svm.dll CUDA library.

using System;
using System.Runtime.InteropServices;

namespace YourNamespace.Interop
{
    internal static class GpuSvmNative
    {
        private const string DllName = "gpu_svm.dll";

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int TrainLinearMultiClassSVM(
            double[] features,
            int[] labels,
            int numSamples,
            int numFeatures,
            int numClasses,
            int epochs,
            double learningRate,
            double C,
            double[] weights,
            double[] biases);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int PredictLinearMultiClassSVM(
            double[] features,
            int numSamples,
            int numFeatures,
            int numClasses,
            double[] weights,
            double[] biases,
            int[] outLabels);
    }
}
