"""Small framework software check. Synthetic tensors are NOT research results."""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import warnings
import torch


def main():
    root = Path(__file__).resolve().parents[1]
    if root != Path('/home/ubuntu/lx_project/industrial_fault_evidence'):
        raise RuntimeError('Project root guard failed')
    if not Path(sys.prefix).resolve().is_relative_to(root):
        raise RuntimeError('Use the project-only environment')
    torch.set_num_threads(2)
    torch.manual_seed(12345)
    output = root / 'outputs/environment/torch_gpu_check.json'
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'software correctness smoke check, not TEP or SCI evidence',
              'python': sys.version, 'prefix': sys.prefix, 'torch': torch.__version__,
              'torch_bundled_cuda': torch.version.cuda, 'host_driver_changes': False}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        report['cuda_available'] = torch.cuda.is_available()
        report['visible_device_count'] = torch.cuda.device_count()
        if not report['cuda_available']:
            report['passed'] = False
            report['warnings'] = [str(w.message) for w in caught]
            output.write_text(json.dumps(report, indent=2))
            raise RuntimeError('CUDA unavailable in the isolated PyTorch environment')
        device = torch.device('cuda:0')
        report['device_name'] = torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(0.10, 0)
        free, total = torch.cuda.mem_get_info(0)
        report['free_bytes_before_check'] = free
        report['total_device_bytes'] = total
        if free < 512 * 1024**2:
            raise RuntimeError('Less than 512 MiB free; do not start check')
        a, b = torch.randn(64, 64), torch.randn(64, 64)
        expected = a @ b
        actual = (a.to(device) @ b.to(device)).cpu()
        error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        report['matmul_max_abs_error'] = error
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).to(device)
        x, y = torch.randn(64, 16, device=device), torch.arange(64, device=device) % 4
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        losses = []
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Nonfinite or absent gradients')
            optimizer.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
        assert losses[-1] < losses[0]
        report['software_fixture_initial_loss'] = losses[0]
        report['software_fixture_final_loss'] = losses[-1]
        report['optimizer_backward_passed'] = True
        report['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
        report['warnings'] = [str(w.message) for w in caught]
        report['passed'] = True
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
