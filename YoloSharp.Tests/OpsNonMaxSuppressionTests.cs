using System.Reflection;
using Data;
using TorchSharp;
using Xunit;
using static TorchSharp.torch;

namespace YoloSharp.Tests;

public sealed class OpsNonMaxSuppressionTests
{
    [Fact]
    public void AllImagesWithoutCandidates_ReturnLiveEmptyTensorsWithExpectedShapes()
    {
        using Tensor prediction = zeros(new long[] { 2, 9, 4 });

        (List<Tensor> output, List<Tensor> keepi) = InvokeNonMaxSuppression(prediction, nc: 2);

        try
        {
            Assert.Equal(2, output.Count);
            Assert.Equal(2, keepi.Count);

            foreach (Tensor tensor in output)
            {
                Assert.Equal(new long[] { 0, 9 }, tensor.shape);
                Assert.Equal(0, tensor.NumberOfElements);
            }

            foreach (Tensor tensor in keepi)
            {
                Assert.Equal(new long[] { 0, 1 }, tensor.shape);
                Assert.Equal(0, tensor.NumberOfElements);
            }
        }
        finally
        {
            DisposeAll(output);
            DisposeAll(keepi);
        }
    }

    [Fact]
    public void BatchWithAndWithoutCandidates_PreservesBothResultLifetimes()
    {
        (List<Tensor> output, List<Tensor> keepi) = InvokeMixedBatchAfterInputIsDisposed();

        try
        {
            Assert.Equal(new long[] { 1, 8 }, output[0].shape);
            Assert.Equal(new long[] { 1 }, keepi[0].shape);
            Assert.Equal(new long[] { 0, 8 }, output[1].shape);
            Assert.Equal(new long[] { 0, 1 }, keepi[1].shape);

            Assert.Equal(8, output[0].NumberOfElements);
            Assert.Equal(0, output[1].NumberOfElements);
            Assert.Equal(0, keepi[1].NumberOfElements);
        }
        finally
        {
            DisposeAll(output);
            DisposeAll(keepi);
        }
    }

    private static (List<Tensor> output, List<Tensor> keepi) InvokeMixedBatchAfterInputIsDisposed()
    {
        using Tensor prediction = zeros(new long[] { 2, 8, 2 });
        prediction[0, 0, 0] = 10;
        prediction[0, 1, 0] = 10;
        prediction[0, 2, 0] = 2;
        prediction[0, 3, 0] = 2;
        prediction[0, 4, 0] = 0.9;
        prediction[0, 5, 0] = 0.1;
        prediction[0, 6, 0] = 42;
        prediction[0, 7, 0] = 84;

        return InvokeNonMaxSuppression(prediction, nc: 2);
    }

    private static (List<Tensor> output, List<Tensor> keepi) InvokeNonMaxSuppression(
        Tensor prediction,
        long nc)
    {
        Type opsType = typeof(Config).Assembly.GetType("YoloSharp.Utils.Ops", throwOnError: true)!;
        MethodInfo method = opsType.GetMethod(
            "non_max_suppression",
            BindingFlags.NonPublic | BindingFlags.Static)!;

        object? result = method.Invoke(
            null,
            new object[]
            {
                prediction,
                0.25f,
                0.45f,
                false,
                300,
                nc,
                0.05f,
                30000,
                7680,
                true,
                false,
                false
            });

        return ((List<Tensor> output, List<Tensor> keepi))result!;
    }

    private static void DisposeAll(IEnumerable<Tensor> tensors)
    {
        foreach (Tensor tensor in tensors)
        {
            tensor.Dispose();
        }
    }
}
