import { createApp } from './api/app.js';

const app = createApp();
try {
  const address = await app.listen({ host: '127.0.0.1', port: Number(process.env.PORT ?? 4780) });
  console.log(`TensorLoom API listening at ${address}`);
  for (const signal of ['SIGINT', 'SIGTERM'] as const) {
    process.once(signal, () => { void app.close(); });
  }
} catch (error) {
  console.error(error);
  await app.close();
  process.exitCode = 1;
}
