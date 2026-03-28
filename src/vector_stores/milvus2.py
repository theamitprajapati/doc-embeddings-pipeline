from typing import List, Dict, Any, Optional
import os
from .base import VectorStore
from ..config import VectorDBConfig, SparseEmbeddingConfig

import logging
import time
from typing import Optional, Tuple, List, Dict, Any


MILVUS_URI='http://localhost:19530'
MILVUS_TOKEN=None
MILVUS_DB='default'
MILVUS_COLLECTION_PREFIX=''
MILVUS_INDEX_TYPE='AUTOINDEX'
MILVUS_METRIC_TYPE='COSINE'
MILVUS_HNSW_M='16'
MILVUS_HNSW_EFCONSTRUCTION='100'
MILVUS_IVF_FLAT_NLIST='128'
collection_name = 'amit_kumar'
RESOURCE_ID_FIELD ="RESOURCE_ID_FIELD_"
from pymilvus import (
    connections,
    utility,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
)



class MilvusClient(VectorStore):
    def __init__(self,config: VectorDBConfig,
        sparse_config: Optional[SparseEmbeddingConfig] = None,):
        super().__init__()
        self.config = config
        self.sparse_config = sparse_config
        self._sparse_provider = None
        self.logger.info("Initializing MilvusClient...")
        # Milvus collection names can only contain numbers, letters, and underscores.
        self.collection_prefix = MILVUS_COLLECTION_PREFIX.replace("-", "_")

        self.logger.debug(
            f"Connecting to Milvus | URI={MILVUS_URI}, DB={MILVUS_DB}, Prefix={self.collection_prefix}"
        )

        connections.connect(
            alias="default",
            uri=MILVUS_URI,
            token=MILVUS_TOKEN,
            db_name=MILVUS_DB,
        )

        # Main collection types for multi-tenancy
        self.MEMORY_COLLECTION = f"{self.collection_prefix}_memories"
        self.KNOWLEDGE_COLLECTION = f"{self.collection_prefix}_knowledge"
        self.FILE_COLLECTION = f"{self.collection_prefix}_files"
        self.WEB_SEARCH_COLLECTION = f"{self.collection_prefix}_web_search"
        self.HASH_BASED_COLLECTION = f"{self.collection_prefix}_hash_based"

        self.shared_collections = [
            self.MEMORY_COLLECTION,
            self.KNOWLEDGE_COLLECTION,
            self.FILE_COLLECTION,
            self.WEB_SEARCH_COLLECTION,
            self.HASH_BASED_COLLECTION,
        ]

        self.logger.info("MilvusClient initialized with shared collections: "
                    + ", ".join(self.shared_collections))

    def collection_exists(self) -> Tuple[str, str]:
        self.logger.debug(f"Mapping collection '{collection_name}' to multi-tenant collection...")

        resource_id = self.config.collection_name

        try:
            if collection_name.startswith("user-memory-"):
                result = (self.MEMORY_COLLECTION, resource_id)
            elif collection_name.startswith("file-"):
                result = (self.FILE_COLLECTION, resource_id)
            elif collection_name.startswith("web-search-"):
                result = (self.WEB_SEARCH_COLLECTION, resource_id)
            elif len(collection_name) == 63 and all(
                c in "0123456789abcdef" for c in collection_name
            ):
                result = (self.HASH_BASED_COLLECTION, resource_id)
            else:
                result = (self.KNOWLEDGE_COLLECTION, resource_id)

            self.logger.debug(f"Resolved to MT collection '{result[0]}' with resource_id '{resource_id}'")
            return result

        except Exception as e:
            self.logger.error(f"Error during collection mapping: {e}")
            raise

    def create_collection(self, mt_collection_name: str, dimension: int):
        print("\n\n\n\n",dimension)
        self.logger.info(f"XXXXXXXXXXXXXXXXXXXXCreating shared collection '{mt_collection_name}' with dim={dimension}")

        fields = [
            FieldSchema(
                name="id", dtype=DataType.VARCHAR, is_primary=True,
                auto_id=False, max_length=36,
            ),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dimension),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name=RESOURCE_ID_FIELD, dtype=DataType.VARCHAR, max_length=255),
        ]

        schema = CollectionSchema(fields, "Shared collection for multi-tenancy")

        try:
            collection = Collection(mt_collection_name, schema)
            self.logger.info(f"Created collection schema for '{mt_collection_name}'")
        except Exception as e:
            self.logger.error(f"Failed creating schema/collection '{mt_collection_name}': {e}")
            raise

        index_params = {
            "metric_type": MILVUS_METRIC_TYPE,
            "index_type": MILVUS_INDEX_TYPE,
            "params": {},
        }

        if MILVUS_INDEX_TYPE == "HNSW":
            index_params["params"] = {
                "M": MILVUS_HNSW_M,
                "efConstruction": MILVUS_HNSW_EFCONSTRUCTION,
            }
        elif MILVUS_INDEX_TYPE == "IVF_FLAT":
            index_params["params"] = {"nlist": MILVUS_IVF_FLAT_NLIST}

        self.logger.debug(f"Creating index on vector: {index_params}")

        try:
            collection.create_index("vector", index_params)
            collection.create_index(RESOURCE_ID_FIELD)
            self.logger.info(f"Indexes created for '{mt_collection_name}'")
        except Exception as e:
            self.logger.error(f"Index creation failed for '{mt_collection_name}': {e}")
            raise

        return collection

    def ensure_payload_indices(self, mt_collection_name: str, dimension: int):
        if not utility.has_collection(mt_collection_name):
            self.logger.warning(f"Collection '{mt_collection_name}' not found. Creating...")
            self.create_collection(mt_collection_name, dimension)
        else:
            self.logger.debug(f"Collection '{mt_collection_name}' already exists.")



    def _get_collection_and_resource_id(self, collection_name: str) -> Tuple[str, str]:
            self.logger.debug(f"Mapping collection '{collection_name}' to multi-tenant collection...")

            resource_id = collection_name

            try:
                if collection_name.startswith("user-memory-"):
                    result = (self.MEMORY_COLLECTION, resource_id)
                elif collection_name.startswith("file-"):
                    result = (self.FILE_COLLECTION, resource_id)
                elif collection_name.startswith("web-search-"):
                    result = (self.WEB_SEARCH_COLLECTION, resource_id)
                elif len(collection_name) == 63 and all(
                    c in "0123456789abcdef" for c in collection_name
                ):
                    result = (self.HASH_BASED_COLLECTION, resource_id)
                else:
                    result = (self.KNOWLEDGE_COLLECTION, resource_id)

                self.logger.debug(f"Resolved to MT collection '{result[0]}' with resource_id '{resource_id}'")
                return result

            except Exception as e:
                self.logger.error(f"Error during collection mapping: {e}")
                raise

    def get_collection_info(self, collection_name: str=collection_name) -> bool:
        self.logger.debug(f"Checking existence of collection '{collection_name}'...")
        mt_collection, resource_id = self._get_collection_and_resource_id(collection_name)

        if not utility.has_collection(mt_collection):
            self.logger.debug(f"Underlying shared collection '{mt_collection}' does not exist")
            return False

        collection = Collection(mt_collection)
        collection.load()

        self.logger.debug(f"Querying resource_id='{resource_id}' inside '{mt_collection}'")
        res = collection.query(expr=f"{RESOURCE_ID_FIELD} == '{resource_id}'", limit=1)

        exists = len(res) > 0
        self.logger.debug(f"Collection '{collection_name}' exists? {exists}")
        return exists

    def upsert(self, collection_name: str, items: List[Any]):
        self.logger.info(f"Upserting {len(items)} items into '{collection_name}'")

        if not items:
            self.logger.warning("Upsert called with empty items list. Aborting.")
            return

        mt_collection, resource_id = self._get_collection_and_resource_id(collection_name)
        dimension = len(items[0]["vector"])

        print("XXXXXXXXXXXXXXXXXXXX",dimension )

        self._ensure_collection(mt_collection, dimension)
        collection = Collection(mt_collection)

        entities = []
        for item in items:
            entities.append({
                "id": item["id"],
                "vector": item["vector"],
                "text": item["text"],
                "metadata": item["metadata"],
                RESOURCE_ID_FIELD: resource_id,
            })

        self.logger.debug(f"Inserting entities into '{mt_collection}' (resource={resource_id})")

        try:
            collection.insert(entities)
            self.logger.info("Upsert completed successfully.")
        except Exception as e:
            self.logger.error(f"Failed inserting into '{mt_collection}': {e}")
            raise


    def search_dense(self, collection_name: str, vectors: List[List[float]], limit: int) -> List[Dict[str, Any]]:
        self.logger.info(f"Searching collection '{collection_name}' with limit={limit}")

        if not vectors:
            self.logger.warning("Search called with empty vectors list.")
            return None

        mt_collection, resource_id = self._get_collection_and_resource_id(collection_name)

        if not utility.has_collection(mt_collection):
            self.logger.warning(f"Search aborted. Collection '{mt_collection}' does not exist.")
            return None

        collection = Collection(mt_collection)
        collection.load()

        self.logger.debug(f"Running vector search filtered by resource_id='{resource_id}'")

        search_params = {"metric_type": MILVUS_METRIC_TYPE, "params": {}}

        try:
            results = collection.search(
                data=vectors,
                anns_field="vector",
                param=search_params,
                limit=limit,
                expr=f"{RESOURCE_ID_FIELD} == '{resource_id}'",
                # 1. ADD "vector" to the output fields so Milvus sends it back
                output_fields=["id", "text", "metadata", "vector"], 
            )
        except Exception as e:
            self.logger.error(f"Search failed in '{mt_collection}': {e}")
            return None

        self.logger.debug("Search completed. Processing results...")

        # 2. Add 'result_vectors' to the tracking lists
        ids, documents, metadatas, distances, result_vectors = [], [], [], [], []

        for hits in results:
            batch_ids, batch_docs, batch_metas, batch_dists, batch_vectors = [], [], [], [], []
            for hit in hits:
                batch_ids.append(hit.entity.get("id"))
                batch_docs.append(hit.entity.get("text"))
                batch_metas.append(hit.entity.get("metadata"))
                batch_dists.append(hit.distance)
                # 3. Extract the vector from the hit
                batch_vectors.append(hit.entity.get("vector"))
                
            ids.append(batch_ids)
            documents.append(batch_docs)
            metadatas.append(batch_metas)
            distances.append(batch_dists)
            result_vectors.append(batch_vectors)

        self.logger.info("Search results ready.")
        
        # 4. Return EVERYTHING, including the vectors to satisfy the SearchResult model
        return SearchResult(
            ids=ids, 
            documents=documents, 
            metadatas=metadatas, 
            distances=distances,
            vectors=result_vectors
        )


    def delete_document(self, collection_name: str, ids: Optional[List[str]] = None, filter: Optional[Dict[str, Any]] = None):
        self.logger.info(f"Deleting from '{collection_name}' ids={ids}, filter={filter}")

        mt_collection, resource_id = self._get_collection_and_resource_id(collection_name)

        if not utility.has_collection(mt_collection):
            self.logger.warning(f"Cannot delete. Collection '{mt_collection}' does not exist.")
            return

        collection = Collection(mt_collection)

        expr = [f"{RESOURCE_ID_FIELD} == '{resource_id}'"]

        if ids:
            id_list_str = ", ".join([f"'{id_val}'" for id_val in ids])
            expr.append(f"id in [{id_list_str}]")

        if filter:
            for key, value in filter.items():
                expr.append(f"metadata['{key}'] == '{value}'")

        final_expr = " and ".join(expr)
        self.logger.debug(f"Delete expression: {final_expr}")

        try:
            collection.delete(final_expr)
            self.logger.info("Delete operation completed.")
        except Exception as e:
            self.logger.error(f"Delete failed: {e}")
            raise
 
    def clear_all(self):
        return True
        self.logger.info(f"Deleting from '{self.config.collection_name}' , filter={filter}")

        mt_collection, resource_id = self.get_collection_info(self.config.collection_name)

        if not utility.has_collection(mt_collection):
            self.logger.warning(f"Cannot delete. Collection '{mt_collection}' does not exist.")
            return

        collection = Collection(mt_collection)

        expr = [f"{RESOURCE_ID_FIELD} == '{resource_id}'"]


        final_expr = " and ".join(expr)
        self.logger.debug(f"Delete expression: {final_expr}")

        try:
            collection.delete(final_expr)
            self.logger.info("Delete operation completed.")
        except Exception as e:
            self.logger.error(f"Delete failed: {e}")
            raise

    def reset(self):
        self.logger.warning("Reset requested. Dropping ALL shared collections!")
        for collection_name in self.shared_collections:
            if utility.has_collection(collection_name):
                try:
                    utility.drop_collection(collection_name)
                    self.logger.info(f"Dropped collection '{collection_name}'")
                except Exception as e:
                    self.logger.error(f"Failed to drop '{collection_name}': {e}")

    def delete_collection(self):
        self.logger.info(f"Deleting logical resource '{self.config.collection_name}' (not full collection)")

        mt_collection, resource_id = self._get_collection_and_resource_id(self.config.collection_name)

        if not utility.has_collection(mt_collection):
            self.logger.warning(f"Cannot delete. Collection '{mt_collection}' does not exist.")
            return

        collection = Collection(mt_collection)

        expr = f"{RESOURCE_ID_FIELD} == '{resource_id}'"
        self.logger.debug(f"Delete expression: {expr}")

        try:
            collection.delete(expr)
            self.logger.info("Logical collection data deleted.")
        except Exception as e:
            self.logger.error(f"Logical delete failed: {e}")
            raise

    def search_sparse(self, filter: Dict[str, Any], limit: Optional[int] = None):
        start_time = time.perf_counter()
        self.logger.info(f"Querying '{self.config.collection_name}' with filter={filter}, limit={limit}")

        mt_collection, resource_id = self._get_collection_and_resource_id(self.config.collection_name)

        if not utility.has_collection(mt_collection):
            self.logger.warning(f"Query aborted. Collection '{mt_collection}' does not exist.")
            end_time = time.perf_counter()
            total_time = end_time - start_time
            self.logger.info(f"Query execution time: {total_time:.4f} seconds")
            return None

        collection = Collection(mt_collection)
        collection.load()

        # Set a reasonable default limit if not provided
        if limit is None:
            limit = 1000  # Default safe limit instead of fetching ALL results
            self.logger.debug(f"No limit specified. Using default limit={limit}")

        expr = [f"{RESOURCE_ID_FIELD} == '{resource_id}'"]
        if filter:
            for key, value in filter.items():
                if isinstance(value, str):
                    expr.append(f"metadata['{key}'] == '{value}'")
                else:
                    expr.append(f"metadata['{key}'] == {value}")

        final_expr = " and ".join(expr)
        self.logger.debug(f"Query expression: {final_expr}")

        try:
            query_start = time.perf_counter()
            results = collection.query(
                expr=final_expr,
                output_fields=["id", "text", "metadata", "vector"],
                limit=limit,
            )
            query_end = time.perf_counter()
            self.logger.info(f"DB query time: {query_end - query_start:.4f} seconds")
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            end_time = time.perf_counter()
            total_time = end_time - start_time
            self.logger.info(f"Query execution time: {total_time:.4f} seconds")
            return None

        self.logger.debug("Query succeeded. Formatting results...")

        ids = [res["id"] for res in results]
        documents = [res["text"] for res in results]
        metadatas = [res["metadata"] for res in results]
        vectors = [res["vector"] for res in results]

        end_time = time.perf_counter()
        total_time = end_time - start_time
        self.logger.info(f"Query execution time: {total_time:.4f} seconds")

        return GetResult(ids=[ids], documents=[documents], metadatas=[metadatas], vectors=[vectors])

    def get_stats(self, collection_name: str):
        self.logger.info(f"Get-all requested for '{collection_name}'")
        return self.query(collection_name, filter={}, limit=None)

    def insert_documents(self, collection_name: str, items):
        self.logger.info(f"Insert called for '{collection_name}' with {len(items)} items")
        return self.upsert(collection_name, items)
    
    def test_connection(self) -> bool:
        """Test if Qdrant is accessible."""
        try:
            # # Test connection by getting collections
            # self.client.get_collections()

            # connection_type = "Cloud" if self.config.url else "Local"
            # self.logger.info(f"Qdrant {connection_type} connection successful")
            return True

        except Exception as e:
            self.logger.error(f"Qdrant connection test failed: {e}")
            return False
