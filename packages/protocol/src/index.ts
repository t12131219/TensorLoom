import Ajv2020, { type AnySchema, type ValidateFunction } from 'ajv/dist/2020';
import addFormats from 'ajv-formats';
import type { FromSchema } from 'json-schema-to-ts';
import { schemas } from './schemas.generated.js';

export type ContractName = keyof typeof schemas;
type SchemaReferences = (typeof schemas)[ContractName];
export type Contract<Name extends ContractName> = FromSchema<(typeof schemas)[Name], {
  references: SchemaReferences[];
}>;
export type Manifest = Contract<'manifest'>;
export type GraphIR = Contract<'graph-ir'>;
export type GraphDiff = Contract<'graph-diff'>;
export type GraphPatchIntent = Contract<'patch-intent'>;
export type ViewOverlay = Contract<'view-overlay'>;
export type WidgetSpec = Contract<'widget-spec'>;
export type KernelRPC = Contract<'kernel-rpc'>;
export type KernelRequest = Extract<KernelRPC, { method: string }>;
export type KernelResponse = Extract<KernelRPC, { id: unknown }>;

const ajv = new Ajv2020({ allErrors: true, strict: true });
addFormats(ajv);
for (const schema of Object.values(schemas)) {
  ajv.addSchema(schema as AnySchema);
}

export function validator<Name extends ContractName>(name: Name): ValidateFunction<Contract<Name>> {
  const compiled = ajv.getSchema<Contract<Name>>(schemas[name].$id);
  if (!compiled) throw new Error(`Missing protocol schema ${name}`);
  return compiled;
}
