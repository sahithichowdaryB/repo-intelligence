import 'package:flutter/material.dart';

import '../models/api_models.dart';

class AnswerScreen extends StatelessWidget {
  const AnswerScreen({super.key, required this.response});

  final QueryResponse response;

  @override
  Widget build(BuildContext context) {
    final citations = response.citations.isNotEmpty
        ? response.citations
        : response.sources
            .map((s) => SourceCitation(functionName: s.functionName, filePath: s.filePath))
            .toList();

    return Scaffold(
      appBar: AppBar(title: const Text('Answer')),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          _AttributionBadge(response: response),
          const SizedBox(height: 16),
          Text(
            response.question,
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: 16),
          SelectableText(
            response.answer,
            style: Theme.of(context).textTheme.bodyLarge,
          ),
          if (response.fallbackReason != null) ...[
            const SizedBox(height: 12),
            Text(
              response.fallbackReason!,
              style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
            ),
          ],
          if (response.confidence != null) ...[
            const SizedBox(height: 8),
            Text(
              'Confidence: ${(response.confidence! * 100).toStringAsFixed(0)}%',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
          const SizedBox(height: 24),
          Text('Cited functions', style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 8),
          if (citations.isEmpty)
            Text(
              'No citations returned.',
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
            )
          else
            ...citations.map((c) => _CitationTile(citation: c)),
        ],
      ),
    );
  }
}

class _AttributionBadge extends StatelessWidget {
  const _AttributionBadge({required this.response});

  final QueryResponse response;

  @override
  Widget build(BuildContext context) {
    final isSearch = response.answeredBySearch;
    final color = isSearch ? Colors.teal : Colors.deepPurple;
    final icon = isSearch ? Icons.search : Icons.auto_awesome;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: color.withValues(alpha: 0.4)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 18, color: color),
          const SizedBox(width: 8),
          Text(
            response.attributionLabel,
            style: TextStyle(color: color, fontWeight: FontWeight.w600),
          ),
        ],
      ),
    );
  }
}

class _CitationTile extends StatelessWidget {
  const _CitationTile({required this.citation});

  final SourceCitation citation;

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: const EdgeInsets.only(bottom: 8),
      child: ListTile(
        leading: const Icon(Icons.code),
        title: Text(citation.functionName),
        subtitle: Text(
          citation.filePath,
          style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
        ),
      ),
    );
  }
}
