/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query.lucenelib;

import org.apache.lucene.search.TopDocs;
import org.opensearch.knn.plugin.stats.KNNCounter;

/**
 * Records per-leg work counters for queries served by the Lucene engine, so that the Lucene, Faiss and
 * memory-optimized search paths all report distance computations in the same unit.
 */
final class LuceneKnnStatsRecorder {

    private LuceneKnnStatsRecorder() {}

    /**
     * Lucene's {@code TopKnnCollector.topDocs()} reports the number of vectors scored during graph
     * traversal in {@code totalHits.value()}, unlike the native k-NN paths which put the result count there.
     */
    static void recordApproximate(final TopDocs perLeafResult) {
        KNNCounter.ANN_DISTANCE_COMPUTATIONS.add(totalHits(perLeafResult));
    }

    /**
     * Lucene's {@code AbstractKnnVectorQuery.exactSearch} reports the accepted-doc count in
     * {@code totalHits.value()}, which is also the number of vectors it scored.
     */
    static void recordExact(final TopDocs perLeafResult) {
        KNNCounter.EXACT_DISTANCE_COMPUTATIONS.add(totalHits(perLeafResult));
    }

    private static long totalHits(final TopDocs perLeafResult) {
        if (perLeafResult == null || perLeafResult.totalHits == null) {
            return 0;
        }
        return perLeafResult.totalHits.value();
    }
}
