using System;

public class GeneralConfusionMatrix
{
    public double[,] Matrix { get; }
    public int Samples { get; }
    public int Classes { get; }
    public double ObservedSamples { get; }

    public GeneralConfusionMatrix(
        double[,] matrix,
        int samples
    )
    {
        if (matrix == null) throw new ArgumentNullException(nameof(matrix));
        if (matrix.Rank != 2) throw new ArgumentException("Matrix must be 2-dimensional.", nameof(matrix));

        int rows = matrix.GetLength(0);
        int cols = matrix.GetLength(1);
        if (rows != cols) throw new ArgumentException("Confusion matrix must be square (NxN).", nameof(matrix));

        if (samples < 0) throw new ArgumentOutOfRangeException(nameof(samples), "Samples must be non-negative.");

        Matrix = (double[,])matrix.Clone();
        Classes = rows;
        Samples = samples;
        ObservedSamples = ComputeTotalSamples();

        if (ObservedSamples > Samples)
            throw new ArgumentException("Provided samples is less than the sum of matrix elements.");
    }

    double ComputeTotalSamples()
    {
        double sum = 0;
        for (int i = 0; i < Classes; i++)
            for (int j = 0; j < Classes; j++)
                sum += Matrix[i, j];
        return sum;
    }

    double RowSum(int row)
    {
        double sum = 0;
        for (int j = 0; j < Classes; j++) sum += Matrix[row, j];
        return sum;
    }

    double ColSum(int col)
    {
        double sum = 0;
        for (int i = 0; i < Classes; i++) sum += Matrix[i, col];
        return sum;
    }

    public double Accuracy()
    {
        double tp = 0;
        for (int i = 0; i < Classes; i++) tp += Matrix[i, i];
        if (Samples == 0) return double.NaN;
        return tp / Samples;
    }

    public double[] PrecisionPerClass()
    {
        var p = new double[Classes];
        for (int i = 0; i < Classes; i++)
        {
            double tp = Matrix[i, i];
            double fp = ColSum(i) - tp;
            double denom = tp + fp;
            p[i] = denom == 0 ? double.NaN : tp / denom;
        }
        return p;
    }

    public double[] RecallPerClass()
    {
        var r = new double[Classes];
        for (int i = 0; i < Classes; i++)
        {
            double tp = Matrix[i, i];
            double fn = RowSum(i) - tp;
            double denom = tp + fn;
            r[i] = denom == 0 ? double.NaN : tp / denom;
        }
        return r;
    }

    public double[] F1PerClass()
    {
        var p = PrecisionPerClass();
        var r = RecallPerClass();
        var f1 = new double[Classes];
        for (int i = 0; i < Classes; i++)
        {
            double pi = p[i], ri = r[i];
            if (double.IsNaN(pi) || double.IsNaN(ri) || (pi + ri) == 0) f1[i] = double.NaN;
            else f1[i] = 2 * pi * ri / (pi + ri);
        }
        return f1;
    }

    // Macro averages: mean of per-class metrics, ignoring NaNs
    static double MacroAverage(double[] values)
    {
        double sum = 0;
        int count = 0;
        foreach (var v in values)
        {
            if (!double.IsNaN(v))
            {
                sum += v;
                count++;
            }
        }
        return count == 0 ? double.NaN : sum / count;
    }

    public double MacroPrecision() => MacroAverage(PrecisionPerClass());
    public double MacroRecall() => MacroAverage(RecallPerClass());
    public double MacroF1() => MacroAverage(F1PerClass());

    // Micro metrics computed from global counts
    public double MicroPrecision()
    {
        double tp = 0, predicted = 0;
        for (int i = 0; i < Classes; i++)
        {
            tp += Matrix[i, i];
            predicted += ColSum(i);
        }
        return predicted == 0 ? double.NaN : tp / predicted;
    }

    public double MicroRecall()
    {
        double tp = 0, actual = 0;
        for (int i = 0; i < Classes; i++)
        {
            tp += Matrix[i, i];
            actual += RowSum(i);
        }
        return actual == 0 ? double.NaN : tp / actual;
    }

    public double MicroF1()
    {
        double p = MicroPrecision();
        double r = MicroRecall();
        if (double.IsNaN(p) || double.IsNaN(r) || (p + r) == 0) return double.NaN;
        return 2 * p * r / (p + r);
    }

    public override string ToString()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"Confusion Matrix ({Classes}x{Classes}), Samples={Samples}, Observed={ObservedSamples:F0}");
        for (int i = 0; i < Classes; i++)
        {
            for (int j = 0; j < Classes; j++)
            {
                sb.Append(Matrix[i, j].ToString("F0").PadLeft(8));
            }
            sb.AppendLine();
        }
        sb.AppendLine($"Accuracy: {Accuracy():P4}");
        sb.AppendLine($"Macro Precision: {MacroPrecision():P4}");
        sb.AppendLine($"Macro Recall: {MacroRecall():P4}");
        sb.AppendLine($"Macro F1: {MacroF1():P4}");
        sb.AppendLine($"Micro Precision: {MicroPrecision():P4}");
        sb.AppendLine($"Micro Recall: {MicroRecall():P4}");
        sb.AppendLine($"Micro F1: {MicroF1():P4}");
        return sb.ToString();
    }
}
    }

