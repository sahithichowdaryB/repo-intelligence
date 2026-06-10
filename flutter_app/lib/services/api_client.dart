import 'dart:convert';

import 'package:http/http.dart' as http;

import '../models/api_models.dart';

String normalizeBaseUrl(String input) {
  var url = input.trim();
  if (url.startsWith('http:') && !url.startsWith('http://')) {
    url = 'http://${url.substring(5)}';
  } else if (url.startsWith('https:') && !url.startsWith('https://')) {
    url = 'https://${url.substring(6)}';
  } else if (!url.startsWith('http://') && !url.startsWith('https://')) {
    url = 'http://$url';
  }
  return url.endsWith('/') ? url.substring(0, url.length - 1) : url;
}

class ApiClient {
  ApiClient({required String baseUrl}) : baseUrl = normalizeBaseUrl(baseUrl);

  final String baseUrl;

  Uri _uri(String path) => Uri.parse('$baseUrl$path');

  Future<void> checkHealth() async {
    final response = await http.get(_uri('/api/v1/health'));
    if (response.statusCode != 200) {
      throw ApiException('Health check failed (${response.statusCode})', statusCode: response.statusCode);
    }
  }

  Future<IngestResponse> ingest({
    required String repoPath,
    bool forceReindex = false,
  }) async {
    final response = await http.post(
      _uri('/api/v1/ingest'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'repo_path': repoPath,
        'force_reindex': forceReindex,
      }),
    );

    if (response.statusCode != 200) {
      throw ApiException(_errorDetail(response), statusCode: response.statusCode);
    }

    return IngestResponse.fromJson(jsonDecode(response.body) as Map<String, dynamic>);
  }

  Future<QueryResponse> ask({
    required String question,
    required String repoPath,
    bool preferLlm = false,
  }) async {
    final response = await http.post(
      _uri('/api/v1/ask'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'question': question,
        'repo_path': repoPath,
        'prefer_llm': preferLlm,
      }),
    );

    if (response.statusCode != 200) {
      throw ApiException(_errorDetail(response), statusCode: response.statusCode);
    }

    return QueryResponse.fromJson(jsonDecode(response.body) as Map<String, dynamic>);
  }

  String _errorDetail(http.Response response) {
    try {
      final body = jsonDecode(response.body) as Map<String, dynamic>;
      final detail = body['detail'];
      if (detail is String) return detail;
      if (detail != null) return detail.toString();
    } catch (_) {}
    return 'Request failed (${response.statusCode})';
  }
}
