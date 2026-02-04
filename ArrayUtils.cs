// ArrayUtils.cs
// Summary: Utility helpers for flattening jagged arrays for GPU interop.

using System;

namespace YourNamespace.Interop
{
    internal static class ArrayUtils
    {
        public static double[] Flatten(double[][] data, out int numSamples, out int numFeatures)
        {
            numSamples = data.Length;
            if (numSamples == 0)
            {
                numFeatures = 0;
                return Array.Empty<double>();
            }

            numFeatures = data[0].Length;
            var flat = new double[numSamples * numFeatures];
            int idx = 0;

            for (int i = 0; i < numSamples; i++)
            {
                var row = data[i];
                if (row.Length != numFeatures)
                    throw new ArgumentException("All rows must have the same length.");

                for (int j = 0; j < numFeatures; j++)
                    flat[idx++] = row[j];
            }

            return flat;
        }
    }
}
