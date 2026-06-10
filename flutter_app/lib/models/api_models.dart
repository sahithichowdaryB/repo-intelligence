class IngestResponse {
  IngestResponse({
    required this.repoPath,
    required this.indexedCount,
    required this.skippedCount,
    required this.deletedCount,
    required this.indexedFiles,
    required this.skippedFiles,
    required this.functions,
    required this.nodeCount,
    required this.edgeCount,
  });

  final String repoPath;
  final int indexedCount;
  final int skippedCount;
  final int deletedCount;
  final List<String> indexedFiles;
  final List<String> skippedFiles;
  final List<Map<String, dynamic>> functions;
  final int nodeCount;
  final int edgeCount;

  factory IngestResponse.fromJson(Map<String, dynamic> json) => IngestResponse(
        repoPath: json['repo_path'] as String,
        indexedCount: json['indexed_count'] as int,
        skippedCount: json['skipped_count'] as int? ?? 0,
        deletedCount: json['deleted_count'] as int? ?? 0,
        indexedFiles: (json['indexed_files'] as List<dynamic>? ?? [])
            .map((e) => e as String)
            .toList(),
        skippedFiles: (json['skipped_files'] as List<dynamic>? ?? [])
            .map((e) => e as String)
            .toList(),
        functions: (json['functions'] as List<dynamic>? ?? [])
            .map((e) => Map<String, dynamic>.from(e as Map))
            .toList(),
        nodeCount: json['node_count'] as int,
        edgeCount: json['edge_count'] as int,
      );
}

class SourceCitation {
  SourceCitation({required this.functionName, required this.filePath});

  final String functionName;
  final String filePath;

  factory SourceCitation.fromJson(Map<String, dynamic> json) => SourceCitation(
        functionName: json['function_name'] as String,
        filePath: json['file_path'] as String,
      );
}

class FunctionSearchResult {
  FunctionSearchResult({
    required this.id,
    required this.functionName,
    required this.summary,
    required this.filePath,
    required this.score,
  });

  final String id;
  final String functionName;
  final String summary;
  final String filePath;
  final double score;

  factory FunctionSearchResult.fromJson(Map<String, dynamic> json) =>
      FunctionSearchResult(
        id: json['id'] as String,
        functionName: json['function_name'] as String,
        summary: json['summary'] as String? ?? '',
        filePath: json['file_path'] as String,
        score: (json['score'] as num).toDouble(),
      );
}

class QueryResponse {
  QueryResponse({
    required this.question,
    required this.answer,
    required this.usedLlm,
    required this.route,
    this.llmProvider,
    this.fallbackReason,
    this.confidence,
    required this.sources,
    required this.citations,
  });

  final String question;
  final String answer;
  final bool usedLlm;
  final String route;
  final String? llmProvider;
  final String? fallbackReason;
  final double? confidence;
  final List<FunctionSearchResult> sources;
  final List<SourceCitation> citations;

  bool get answeredBySearch => !usedLlm || route == 'retrieval';

  String get attributionLabel {
    if (answeredBySearch) return 'Answered by search';
    final provider = llmProvider ?? 'LLM';
    if (provider == 'openrouter') return 'Answered by Claude';
    if (provider == 'cursor') return 'Answered by Cursor';
    return 'Answered by $provider';
  }

  factory QueryResponse.fromJson(Map<String, dynamic> json) => QueryResponse(
        question: json['question'] as String,
        answer: json['answer'] as String,
        usedLlm: json['used_llm'] as bool? ?? false,
        route: json['route'] as String? ?? 'retrieval',
        llmProvider: json['llm_provider'] as String?,
        fallbackReason: json['fallback_reason'] as String?,
        confidence: (json['confidence'] as num?)?.toDouble(),
        sources: (json['sources'] as List<dynamic>? ?? [])
            .map((e) => FunctionSearchResult.fromJson(e as Map<String, dynamic>))
            .toList(),
        citations: (json['citations'] as List<dynamic>? ?? [])
            .map((e) => SourceCitation.fromJson(e as Map<String, dynamic>))
            .toList(),
      );
}

class ApiException implements Exception {
  ApiException(this.message, {this.statusCode});

  final String message;
  final int? statusCode;

  @override
  String toString() => message;
}
