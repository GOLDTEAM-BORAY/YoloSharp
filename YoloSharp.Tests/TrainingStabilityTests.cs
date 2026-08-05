using System.Reflection;
using Data;
using TorchSharp;
using TorchSharp.Modules;
using Xunit;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.optim;

namespace YoloSharp.Tests;

public sealed class TrainingStabilityTests
{
    [Fact]
    public void EmptyTargetScores_UseFiniteUnitDenominator()
    {
        using IDisposable scope = NewDisposeScope();
        using Tensor targetScores = zeros(new long[] { 2, 16, 1 });

        using Tensor denominator = InvokeNormalizeTargetScoreSum(targetScores);

        Assert.Equal(ScalarType.Float32, denominator.dtype);
        Assert.Equal(1.0f, denominator.ToSingle());
    }

    [Fact]
    public void NonEmptyTargetScores_PreserveActualSum()
    {
        using IDisposable scope = NewDisposeScope();
        using Tensor targetScores = tensor(new float[] { 0.25f, 0.75f, 1.5f });

        using Tensor denominator = InvokeNormalizeTargetScoreSum(targetScores);

        Assert.Equal(2.5f, denominator.ToSingle());
    }

    [Fact]
    public void MixedPrecisionStep_ClearsGradientsAfterSuccessfulUpdate()
    {
        using var model = new ScalarModel(ScalarType.Float16);
        using Optimizer optimizer = new SGD(model.parameters(), lr: 0.1);
        using var amp = new AMPWrapper(model, optimizer, ScalarType.Float16, CPU);
        using Tensor input = ones(new long[] { 1 }, dtype: ScalarType.Float16);
        using Tensor output = amp.Forward(input)[0];
        using Tensor loss = output.to(ScalarType.Float32).square().sum();

        amp.Step(loss);

        Assert.All(model.parameters(), parameter =>
            Assert.True(parameter.grad is null || parameter.grad.abs().sum().ToSingle() == 0));
    }

    [Fact]
    public void Step_RejectsNonFiniteLossBeforeBackward()
    {
        using var model = new ScalarModel(ScalarType.Float32);
        using Optimizer optimizer = new SGD(model.parameters(), lr: 0.1);
        using var amp = new AMPWrapper(model, optimizer, ScalarType.Float32, CPU);
        using Tensor loss = tensor(float.NaN, requires_grad: true);

        ArithmeticException error = Assert.Throws<ArithmeticException>(() => amp.Step(loss));

        Assert.Contains("NaN or Infinity", error.Message);
    }

    private static Tensor InvokeNormalizeTargetScoreSum(Tensor targetScores)
    {
        Type lossType = typeof(Config).Assembly.GetType("YoloSharp.Utils.Loss", throwOnError: true)!;
        MethodInfo method = lossType.GetMethod(
            "NormalizeTargetScoreSum",
            BindingFlags.NonPublic | BindingFlags.Static)!;

        return (Tensor)method.Invoke(null, new object[] { targetScores })!;
    }

    private sealed class ScalarModel : torch.nn.Module<Tensor, Tensor[]>
    {
        private readonly Parameter _weight;

        public ScalarModel(ScalarType dtype)
            : base(nameof(ScalarModel))
        {
            _weight = Parameter(ones(new long[] { 1 }, dtype: dtype), requires_grad: true);
            RegisterComponents();
        }

        public override Tensor[] forward(Tensor input)
        {
            return new[] { input * _weight };
        }
    }
}
