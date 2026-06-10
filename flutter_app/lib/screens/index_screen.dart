import 'package:flutter/material.dart';

import '../models/api_models.dart';
import '../services/api_client.dart';

class IndexScreen extends StatefulWidget {
  const IndexScreen({
    super.key,
    required this.baseUrl,
    required this.repoPath,
  });

  final String baseUrl;
  final String repoPath;

  @override
  State<IndexScreen> createState() => _IndexScreenState();
}

class _IndexScreenState extends State<IndexScreen> {
  bool _loading = false;
  bool _forceReindex = false;
  String? _error;
  IngestResponse? _result;

  Future<void> _runIngest() async {
    setState(() {
      _loading = true;
      _error = null;
    });

    try {
      final result = await ApiClient(baseUrl: widget.baseUrl).ingest(
        repoPath: widget.repoPath,
        forceReindex: _forceReindex,
      );
      setState(() => _result = result);
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(24),
      children: [
        Text('Index / Ingest', style: Theme.of(context).textTheme.headlineSmall),
        const SizedBox(height: 8),
        Text(
          widget.repoPath,
          style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                fontFamily: 'monospace',
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
        ),
        const SizedBox(height: 24),
        SwitchListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text('Force re-index'),
          subtitle: const Text('Re-embed all files even when unchanged'),
          value: _forceReindex,
          onChanged: _loading ? null : (v) => setState(() => _forceReindex = v),
        ),
        const SizedBox(height: 8),
        FilledButton.icon(
          onPressed: _loading ? null : _runIngest,
          icon: _loading
              ? const SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Icon(Icons.cloud_upload_outlined),
          label: Text(_loading ? 'Indexing…' : 'Run ingest'),
        ),
        if (_error != null) ...[
          const SizedBox(height: 16),
          Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
        ],
        if (_result != null) ...[
          const SizedBox(height: 32),
          _StatusCard(result: _result!),
        ],
      ],
    );
  }
}

class _StatusCard extends StatelessWidget {
  const _StatusCard({required this.result});

  final IngestResponse result;

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Last ingest', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 16),
            _StatRow(label: 'Indexed functions', value: '${result.indexedCount}'),
            _StatRow(label: 'Skipped', value: '${result.skippedCount}'),
            _StatRow(label: 'Deleted', value: '${result.deletedCount}'),
            _StatRow(label: 'Graph nodes', value: '${result.nodeCount}'),
            _StatRow(label: 'Graph edges', value: '${result.edgeCount}'),
            if (result.indexedFiles.isNotEmpty) ...[
              const SizedBox(height: 16),
              Text('Indexed files', style: Theme.of(context).textTheme.titleSmall),
              const SizedBox(height: 8),
              ...result.indexedFiles.map(
                (f) => Padding(
                  padding: const EdgeInsets.only(bottom: 4),
                  child: Text(f, style: const TextStyle(fontFamily: 'monospace', fontSize: 12)),
                ),
              ),
            ],
            if (result.functions.isNotEmpty) ...[
              const SizedBox(height: 16),
              Text('Functions', style: Theme.of(context).textTheme.titleSmall),
              const SizedBox(height: 8),
              ...result.functions.take(10).map((fn) {
                final name = fn['function_name'] ?? fn['id'] ?? 'unknown';
                return ListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  leading: const Icon(Icons.functions, size: 18),
                  title: Text(name.toString()),
                );
              }),
              if (result.functions.length > 10)
                Text('+ ${result.functions.length - 10} more'),
            ],
          ],
        ),
      ),
    );
  }
}

class _StatRow extends StatelessWidget {
  const _StatRow({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label),
          Text(value, style: const TextStyle(fontWeight: FontWeight.w600)),
        ],
      ),
    );
  }
}
